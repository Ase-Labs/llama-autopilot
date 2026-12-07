# Llama Autopilot

## Überblick

Llama Autopilot ist eine lokale Steuer- und Optimierungsschicht vor llama.cpp `llama-server`; die Inferenz selbst bleibt bei llama.cpp.
Das Programm liest GGUF-Modelle direkt aus, erkennt CPU/RAM/GPU/VRAM und misst beim ersten Start eines Modells mit temporären Servern reale Startparameter (u. a. uBatch/Batch, Flash Attention, KV-Typen, Tensor-Split, MTP).
Der gefundene Sweetspot wird je Modell, Hardware, llama.cpp-Build und Kontextgröße dauerhaft gespeichert. Im Betrieb wählt ein lokaler Completion Guardian auf dem öffentlichen API-Port das passende Kontextprofil und verhindert, dass Antworten still an `max_tokens` abgeschnitten werden.

- **Status:** Alpha / Forschungsstand (v1.3.2.1). Eigene RAM↔VRAM-Pipeline, nativer KV-Prime-Cache und eigene CUDA-Kernels sind noch nicht enthalten (siehe `PROJECT_PLAN.md`).
- **Voraussetzungen:** Windows (Startskripte), Python 3.9+ ohne externe Pakete, ein vorhandener llama.cpp-Build mit `llama-server`. Die Kontext-Kurve wird für vollständig CUDA-residente Modelle gemessen.
- **Schnellstart:** `.\start.ps1` oder `start.bat` ausführen. Die Weboberfläche läuft standardmäßig unter `http://127.0.0.1:8777`, der API-Port ist 8080; Optionen zeigt `python llama_autopilot.py --help`. Konfiguration, Profile und Logs liegen unter `%APPDATA%\llama-autopilot`.
- **Tests:** `python tests/run_tests.py` (jeder Test in einem eigenen Prozess, mit simulierten `llama-server`-Programmen). Bekannte Einschränkung unter Windows: Vier Tests (`tuner_end_to_end`, zwei MTP-Tests, `auto_first_use`) schlagen fehl, weil beim Beenden der `.bat`-Testserver nur `cmd.exe` gestoppt wird und der simulierte Server weiterläuft.
- **Lizenz:** MIT – siehe [`LICENSE`](LICENSE). Nutzung, Änderung und Weitergabe sind frei, auch kommerziell; der Urhebervermerk „Copyright (c) 2026 Ahmet Ase“ muss erhalten bleiben.
- **Verwandtes Projekt:** [ACI Runtime Profiler](https://github.com/schopferahmet/aci-runtime-profiler) – Betriebs- und Beobachtungsschicht für `llama-server` mit REST-API, Healthwatch und Slot-Orchestrierung.

---

# Llama Autopilot v1.3.2.1


> **v1.3.2.1 Hotfix:** Wenn bereits eine Kontext-Kurve vorhanden ist, wird beim normalen Start ohne neue Messung automatisch das größte gemessene Kontextprofil verwendet. Beispiel: ein bestätigtes 262.144-Token-Profil startet direkt mit 262.144 Token und seinem eigenen gespeicherten Sweetspot.
**Einmal einmessen → Sweetspot je Kontextgröße speichern → im laufenden Betrieb das passende Profil wählen → lange Antworten nicht mehr still an `max_tokens` abschneiden.**

Llama Autopilot bleibt eine lokale Steuer- und Optimierungsschicht vor `llama-server`. Die Inferenz selbst bleibt bei llama.cpp. v1.3.2 baut auf dem statischen v1.3.1-Autotuner auf und ergänzt eine Kontextdimension sowie einen lokalen Completion Guardian.

## 1. Sweetspot ist jetzt kontextgrößenabhängig

Ein Modell besitzt nicht mehr nur einen Gewinner. Autopilot kann für mehrere Kontextgrößen jeweils einen vollständigen eigenen Sweetspot messen und dauerhaft speichern:

```text
Modell + Hardware + llama.cpp-Build
│
├─ 8k    → eigener Sweetspot
├─ 16k   → eigener Sweetspot
├─ 32k   → eigener Sweetspot
├─ 64k   → eigener Sweetspot
├─ 128k  → eigener Sweetspot
└─ ... bis zum stabilen/trainierten Limit
```

Jeder Punkt darf andere Werte besitzen, z. B. uBatch, Batch, Flash Attention, KV-Typ, MTP, Tensor-Split, Split-Modus oder Main-GPU. Ein Nachbarprofil dient nur als Seed; die Ziel-Kontextgröße wird beim Tuning hart festgehalten.

Die Kurve wird bei vollständig CUDA-residenten Modellen beim ersten Start einmalig eingemessen, wenn die entsprechende Option aktiv ist. Danach werden die gespeicherten Profile wiederverwendet.

## 2. Laufzeit-Optimierung

Der öffentliche API-Port kann über den **Completion Guardian** dauerhaft gleich bleiben. Intern darf Autopilot zwischen bereits eingemessenen Kontextprofilen wechseln.

Vor einer Chat-Anfrage wird die tatsächliche Eingabetokenzahl ermittelt. Dazu kommt eine konfigurierbare Antwortreserve. Autopilot wählt anschließend das kleinste bereits gelernte Kontextprofil, das die Anfrage sicher aufnehmen kann. Größer wird sofort gewechselt; kleiner nur mit Hysterese, damit der Server nicht ständig neu geladen wird.

Reale Prompt-/Decode-Timings werden zurück in das jeweilige Kontextprofil geschrieben. Zusätzlich lernt Autopilot aus den realen Antwortlängen eine vorsichtige Antwortreserve (90%-Quantil mit Puffer). Werden die Antworten im Alltag länger, startet eine künftige Anfrage dadurch früher mit einem größeren Kontextprofil. Die UI zeigt Mess- und Laufzeitwerte sowie die aktuell gelernte Reserve.

## 3. Completion Guardian gegen abgeschnittene Antworten

Wenn `guardian_unlimited_output` aktiv ist, behandelt Autopilot Client-Felder wie `max_tokens`, `max_completion_tokens` oder `n_predict` nicht mehr als stille Abschneidegrenze. Für die llama.cpp-Completion-Endpunkte wird ein unbegrenztes Generationsbudget verwendet.

Bei nicht-streamenden Chat-Completions gilt zusätzlich:

```text
Antwort
  ↓
natürlich beendet? ── ja → ausgeben
  │
  nein: length/truncated
  ↓
automatisch fortsetzen
  ↓
Teile zusammenführen
  ↓
eine Antwort an den Client
```

Die Anzahl automatischer Recovery-Fortsetzungen besitzt nur eine Sicherheitsobergrenze gegen fehlerhafte Endlosschleifen. Wird selbst dann keine natürliche Beendigung erreicht, liefert Autopilot **kein stilles Ende**, sondern markiert die Antwort ausdrücklich als `autopilot_incomplete`. Ist schon die Eingabe selbst größer als das größte gelernte CUDA-Kontextprofil, wird die Anfrage explizit mit einem Kapazitätsfehler abgelehnt statt vom Backend still gekürzt.

Streaming bleibt echtes Streaming. Dort entfernt der Guardian die künstliche Output-Grenze vor dem Start; ein bereits ausgelieferter Stream wird nicht rückwirkend neu zusammengesetzt.

## 4. Bedienung

### Neuer Modellstart

Wenn das Modell vollständig CUDA-resident planbar ist und noch keine Kontextprofile besitzt:

```text
Modell wählen
→ Einmessen & starten
→ Kontext-Kurve wird einmalig gemessen
→ Sweetspot je Kontextgröße wird gespeichert
→ Server startet automatisch
```

Manuell kann die Messung über **„Kontext-Kurve einmessen“** erneut gestartet werden.

### Späterer Start desselben Modells

```text
Modell erkannt
→ gespeicherte Kontextprofile laden
→ passendes Profil anwenden
→ Server starten
```

### Laufende Nutzung

```text
App/Client → öffentlicher Autopilot-Port (z. B. 8080)
            → Completion Guardian
            → passendes Kontextprofil
            → interner llama-server-Port
```

## 5. Neue Einstellungen

- **Sweetspot je Kontextgröße lernen**
- **Im Betrieb passendes Kontextprofil wählen und reale Leistung lernen**
- **Completion Guardian auf dem öffentlichen API-Port**
- **Lange Antworten nicht durch max_tokens abschneiden**
- **Antwortreserve pro Anfrage** (Standard: 8192 Token)

## 6. Was aus v1.3.1 erhalten bleibt

Der bisherige tiefe Autotuner bleibt vollständig erhalten und wird pro Kontextpunkt genutzt, darunter:

- stabiler Memory-Fit-Sockel vor Speed-Tuning
- uBatch / Batch / Threads
- GPU-/Tensor-Split, ROW/TENSOR-Modi und Main-GPU
- Flash Attention inklusive explizitem OFF
- KV-Typen / KV-Offload
- MTP `n_max` und `p_min`
- Feature-Interaktionssuche und Joint Refinement
- deterministische Output-Kontrolle für spekulative Kandidaten
- Original-Baseline, Gewinner-Provenienz und Mehrfachmessung
- persistente Profile pro Modell/Hardware/Build

## 7. Bewusste Grenze vor v1.4

v1.3.2 enthält **noch keine eigene RAM↔VRAM-Pipeline, keinen nativen KV-Prime-Cache und keine eigenen CUDA-Kernels**. Zuerst wird die Leistungs-/Kontextkurve vollständig CUDA-residenter Modelle vermessen und im Alltag automatisch genutzt. Diese Kurve wird später die Referenz für KV-Prime und die native Pipeline.

## Start

Windows:

```powershell
.\start.ps1
```

oder:

```bat
start.bat
```

Autopilot öffnet seine lokale Weboberfläche. Alle Modell- und Tuningdaten bleiben lokal.
