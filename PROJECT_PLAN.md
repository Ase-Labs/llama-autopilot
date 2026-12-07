# Llama Autopilot – verbindlicher Projektplan

Stand: 12.08.2026  
Aktuelle Produktversion: **v1.3.2.1**

## 1. Produktziel

Llama Autopilot ist **ein einziges lokales Produkt** für GGUF/llama.cpp-Inferenz.

Der Benutzer soll im Normalfall nur:

```text
Modell wählen → START
```

machen müssen.

Beim ersten Einsatz eines Modells darf Autopilot Zeit investieren, um die reale Zielhardware zu vermessen. Danach muss das Ergebnis persistent sein und bei demselben Modell automatisch wiederverwendet werden.

Hauptziel:

> Vorhandene Hardware und vorhandene llama.cpp-Funktionen so effizient wie möglich nutzen, bevor eigene native Inferenzmechanismen ergänzt werden.

## 2. Architekturgrenzen

1. **llama.cpp bleibt primärer Inferenzkern.**
2. **Python bleibt Control Plane:** Discovery, GGUF-Analyse, Planung, Tuner, UI, Profilverwaltung.
3. **Zeitkritische Tokenpfade werden später nativ:** Memory Manager, KV-Tiering, CUDA-Streams, Worker, NUMA.
4. Es gibt keine getrennten Endprodukte „Autoloader“, „Maestro“ und „KV-Prime“. Brauchbare Ideen werden interne Module von **Llama Autopilot**.
5. Kein stiller CPU-Fallback nach GPU-/CUDA-Buildfehlern.
6. Eine Optimierung muss mindestens einen echten Nutzen liefern: mehr Decode-Durchsatz, mehr nutzbarer Kontext, geringerer Speicherbedarf, höhere Stabilität oder deutlich einfachere Bedienung.

## 3. Gesamtarchitektur

```text
┌─────────────────────────────────────────────┐
│              LLAMA AUTOPILOT                │
├─────────────────────────────────────────────┤
│ Discovery                                   │
│  ├─ Hardware                                │
│  ├─ GGUF                                    │
│  ├─ llama.cpp Capabilities                  │
│  └─ Topologie                               │
│                    ↓                        │
│ Initial Planner                             │
│                    ↓                        │
│ Adaptive Auto-Learning Tuner                │
│                    ↓                        │
│ Persistent Model Profile Memory             │
│                    ↓                        │
│ Runtime / Memory Scheduler                  │
│                    ↓                        │
│ llama.cpp Backend                           │
└─────────────────────────────────────────────┘
```

## 4. Phase 1.0–1.2 – umgesetzt

### Discovery und Planner

- GGUF binär lesen
- Architektur, Layer, Tensorgrößen, Quantisierung, Kontext, KV-Struktur erfassen
- Dense/MoE/Recurrent-Hinweise erkennen
- CPU/RAM/GPU/VRAM erkennen
- Full-GPU-, Q8-KV-, MoE-, Layer-Offload- und CPU-Strategien
- initialer Multi-GPU-Split anhand verfügbarem VRAM
- Max-Context Host-KV über vorhandenes `--no-kv-offload`

### llama.cpp Capability Layer

- `--help` / `--version` auswerten
- nur tatsächlich vorhandene Flags verwenden
- Flash Attention, MTP, KV-Typen, Split-Funktionen usw. versionsabhängig behandeln

### CUDA-/Start-Recovery

- PTX-Toolchain-Fehler erkennen
- CUDA-Architektur-Mismatch erkennen
- NVIDIA-Treiber / Compute Capability / CUDA-ARCHS sichtbar machen
- inkompatible Binaries hardware+treiber+dateispezifisch merken
- alternativen GPU-Build automatisch versuchen
- Fit-Crash erkennen
- einmaliger Retry mit `--fit off`
- erfolgreichen Workaround dauerhaft für die Binary merken
- persistente Server-/Crashlogs
- keine stille CPU-Ausweichroute

### Tuner v1.2

- temporäre lokale llama-server
- HTTP-Health-Readiness statt bloß TCP-Port
- reale Inferenzmessungen
- Median Decode Token/s
- uBatch-Suche
- Zwei-GPU-Split-Suche
- Kombination von Koordinaten-Gewinnern
- Flash Attention / KV Q8 / Host-KV / MTP 1–3
- 2-%-Rauschschwelle
- Profile pro Modell + Hardware + Build + Betriebsprofil

## 5. Phase 1.3 – **AUTOMATIC MODEL LEARNING** – umgesetzt

### Ziel

Aus dem erfolgreichen manuellen Tuning wird eine echte Autopilot-Fähigkeit:

> Ein unbekanntes Modell wird beim ersten Start automatisch eingemessen. Das Ergebnis wird gespeichert. Bei allen späteren Starts desselben Modells wird automatisch der beste gemessene Zustand verwendet.

### 5.1 First-Use Auto-Tuning

Default:

```text
autotune_first_use = true
```

Ablauf:

```text
Start gedrückt
  ↓
Profil für Modell+Hardware+Build vorhanden?
  ├─ JA  → sofort anwenden → Server starten
  └─ NEIN
       ↓
     tief einmessen
       ↓
     Gewinner speichern
       ↓
     Server automatisch starten
```

Manuelle Performance-Overrides dürfen die automatische Messung blockieren; in diesem Fall bleibt die normale manuelle Startfähigkeit erhalten.

### 5.2 Pfadunabhängige Modellidentität

v1.2 verwendete den Dateipfad im Modellfingerprint. Das ist für ein persistentes Produkt zu schwach.

v1.3 verwendet:

- Dateigröße je GGUF-Shard
- Stichprobe am Anfang
- Stichprobe in der Mitte
- Stichprobe am Ende
- Architekturmerkmale
- Quantisierung
- Layer-/Kontext-/Experten-/MTP-Merkmale

Dadurch bleibt das Profil wiedererkennbar, wenn dasselbe Modell lediglich verschoben wird.

### 5.3 Migration alter Profile

Bestehende v1.2.x-Profile werden nicht weggeworfen.

Beim ersten Zugriff:

```text
v1.3-Key fehlt
  ↓
v1.2-Key passt exakt zu Hardware+Build+Modell?
  ↓
Profil nach v1.3 migrieren
```

### 5.4 Buildwechsel

Ein anderer llama.cpp-Build bleibt eine andere Laufzeitumgebung und erhält einen neuen Schlüssel.

Ein altes v1.3-Profil desselben Modells auf derselben Hardware darf aber als **Mess-Seed** verwendet werden.

### 5.5 MTP-Erkennung

Nicht nur Dateiname.

Erkennungsquellen:

- GGUF-Metadaten wie `*.nextn_predict_layers`
- verwandte MTP-Metadaten
- MTP-/nextn-Tensorhinweise
- Dateiname/Modellname als Fallback

### 5.6 Adaptive MTP-Tiefe

v1.3 startete mit `n_max` 1–3 und erweiterte bei weiter steigendem Randgewinner bis 6. v1.3.1 behandelt MTP zusätzlich als zweidimensionales Problem: sofern der Build `--spec-draft-p-min` anbietet, werden `n_max` und `p_min` gemeinsam gemessen. Die adaptive Erweiterung kann bis `n_max=16` gehen, wenn höhere Draft-Tiefen real weiter gewinnen.

Damit wird kein globaler MTP-Wert behauptet. Jedes Modell, jeder Build und jede Hardware dürfen einen anderen Sweetspot besitzen.

### 5.7 Joint Refinement

Nach Feature-Tuning wird der aktuelle Gesamtgewinner erneut lokal optimiert:

```text
Gewinner
  ├─ uBatch-Nachbarschaft
  └─ GPU-Split-Nachbarschaft
```

Wichtig: Ein Parameter wird nicht als unabhängig behandelt, wenn MTP/KV/Flash den Laufzeitpfad verändert haben.

### 5.8 Output-Invarianz für MTP

Für deterministische Tuningläufe wird eine Ausgabe-Signatur erzeugt.

MTP darf nicht als Gewinner übernommen werden, wenn seine Referenzausgabe gegenüber der deterministischen Baseline abweicht. Geschwindigkeit allein ist kein gültiger Gewinn, wenn damit der Ziel-Tokenpfad verändert wird.

### 5.9 Persistentes Profilformat v3

Ein v1.3-Eintrag enthält mindestens:

```text
created_at
app_version
tuning_schema
profile
model_fingerprint
hardware_fingerprint
build_fingerprint
model_name
model_path
binary_path
overrides
decode_tps
prompt_tps
original_baseline_tps
session_baseline_tps
baseline_tps
best_seen_tps
best_seen_label
winner_label
winner_source
noise_pct
required_gain_pct
improvement_pct
results
```

## 6. Definition of Done für v1.3

v1.3 ist fertig, wenn:

1. Ein neues simuliertes Modell beim ersten Start automatisch tief eingemessen wird.
2. Nach dem Tuning der Server selbständig mit dem Gewinner startet.
3. Das Profil persistent gespeichert wird.
4. Der zweite Start desselben Modells keine erneute Einmessung auslöst.
5. Das gespeicherte Profil automatisch im Plan/Command erscheint.
6. Dasselbe Modell nach Pfadwechsel denselben Fingerprint erhält.
7. Ein v1.2-Profil migriert werden kann.
8. MTP-Suche über 3 hinaus adaptiv erweitert werden kann.
9. Nach MTP-Gewinn uBatch/Split nochmals gemeinsam verfeinert werden.
10. Ein deterministisch abweichender MTP-Kandidat nicht automatisch gewählt wird.

## 6A. Phase 1.3.1 – Robust Static Autotuner – umgesetzt

v1.3.1 schließt die real beobachteten Lücken vor einer eigenen RAM↔VRAM-Pipeline:

- **Load-Stability vor Speed:** ein Kandidat muss real laden, bevor er als Tuning-Sockel dient.
- **Capacity Recovery:** mehr CPU-MoE, kleinere uBatch, weniger GPU-Layer und optional `no-repack` werden abgestuft als Rettungskandidaten gemessen.
- **llama.cpp Auto-Fit als Kandidat:** `--fit`/`--fit-target` darf selbst gegen Autopilot antreten; Placement-Flags bleiben dabei bewusst unset.
- **Exakte Profil-Reproduktion:** insbesondere `flash_attn=false` wird als explizites OFF wiederhergestellt.
- **Breitere Suchdimensionen:** Batch/uBatch, Threads, CPU-MoE-Grenze, `row`/`tensor`-Split inklusive Main-GPU, NUMA, mmap, repack, op-offload, KV und Flash.
- **MTP zweidimensional:** `n_max` und `p_min` werden gemeinsam gesucht; wenn sinnvoll bis `n_max=16`.
- **Feature-Interaktions-Sweep + Joint Refinement:** der globale Gewinner bekommt einen zweiten Feature-Pass und wird danach lokal in uBatch, Split und CPU-MoE verfeinert.
- **Gewinnerbestätigung:** tiefe Suche bestätigt den Sieger in fünf Runs und berücksichtigt beobachtetes Messrauschen.
- **Unveränderliche Original-Baseline:** spätere Sitzungen dürfen den ausgewiesenen Langzeitgewinn nicht durch eine neue Baseline aufblasen.
- **Profil-Schema v3:** speichert Gewinnerherkunft, Session-Baseline, Best-Seen, Noise und die vollständigen Overrides.

Damit ist die **statische/pre-start Optimierung über vorhandene llama.cpp-Regler weitgehend ausgeschöpft**. Weitere große Gewinne erfordern entweder workload-/kontextabhängige Laufzeitadaptation oder die geplante eigene Memory-Pipeline.


## 6B. Phase 1.3.2 – Context-Aware Autopilot – umgesetzt

Die statische v1.3.1-Suche wird pro Kontextgröße wiederverwendet. Ein Modell besitzt dadurch eine gespeicherte Kontext→Sweetspot-Kurve statt nur eines Startprofils.

Verbindlicher Ablauf:

```text
neues vollständig CUDA-residentes Modell
→ Kontextanker bestimmen
→ jeden Anker tief tunen
→ Sweetspot je Größe speichern
→ öffentliche Guardian-API starten
→ tatsächliche Eingabetokens beobachten
→ kleinstes ausreichend großes gelerntes Profil wählen
→ reale TPS als Runtime-Samples zurücklernen
```

Antwortintegrität gehört ab dieser Phase zur Runtime: künstliche Client-Outputlimits werden im Unlimited-Modus entfernt. Explizite Length/Truncation-Enden nicht-streamender Chat-Antworten lösen automatische Fortsetzungen aus; ein nicht lösbarer Restzustand wird sichtbar als unvollständig markiert und nie still verschwiegen.

Die Kontext-Kurve ist die Messreferenz für Phase 1.4. KV-Prime muss später nachweisen, dass die Kurve bei großem Kontext nach rechts und/oder oben verschoben wird.

## 7. Phase 1.4 – Telemetrie

Ziel: konkrete Flaschenhälse sichtbar machen.

Geplant:

- TTFT
- Prompt-TPS und Decode-TPS getrennt
- VRAM Peak
- GPU-Auslastung
- MTP Acceptance Rate
- Draft-/Verify-Zeit
- optional PCIe RX/TX
- Kandidaten-Abbruchgründe normalisieren
- JSON/CSV-Export
- Build-gegen-Build-Vergleich

## 8. Phase 1.5 – Kontextabhängige Profile

Ein einzelner Sweetspot muss nicht bei 4k und 128k identisch sein.

Geplant:

```text
0–4k
4–16k
16–32k
32–64k
64k+
```

Autopilot darf unterschiedliche MTP-/KV-/Batch-/Split-Konfigurationen je Kontextbereich lernen.

## 9. Phase 1.6 – Hardwaretopologie als aktiver Planner-Input

- GPU↔GPU P2P
- PCIe-/NVLink-Typ
- reale Host↔GPU-Bandbreite
- NUMA-Zuordnung
- CPU-Affinität
- RAM-Bandbreite je NUMA-Knoten
- Split-/Main-GPU-Strategie daraus ableiten

## 10. Phase 2.0 – Unified Native Runtime Foundation

Hier werden brauchbare Maestro-Ideen zum internen nativen Runtime-Unterbau.

```text
native/
  memory/
    mapped_model
    pinned_pool
    numa_allocator
    budget
  scheduler/
    gpu_worker
    transfer_queue
    events
  backend/
    llama_adapter
```

Noch kein eigener kompletter Inferenzrunner.

## 11. Phase 2.1 – KV-Prime Rebuild

KV-Prime wird internes KV-Subsystem.

Page-Metadaten:

```text
Page-ID
Tokenbereich
Quant-Typ
Location
State
Owner-GPU
Host-Pointer
Device-Pointer
K/V-Scale
last_use
ref_count
```

Speicherstufen:

```text
L0 GPU VRAM
L1 pinned Host Staging
L2 normaler RAM
```

Page-Größe wird gemessen, nicht dogmatisch auf 16 Token festgelegt.

## 12. Phase 2.2 – KV Tiering / Streaming

Die reale Messung mit komplettem Host-KV zeigte einen massiven Durchsatzverlust. Ziel ist daher **nicht** „KV einfach in RAM legen“, sondern Datenbewegung organisieren.

Geplant:

```text
GPU-residente KV-Pages
       +
Host-RAM-Pages
       +
pinned Staging Ring
       +
async CUDA Copy Streams
       +
Double/Triple Buffering
```

Bei Full Attention müssen alte KV-Daten weiterhin berücksichtigt werden. Ein kleines „Hot Window“ allein ersetzt keine exakte Attention.

## 13. Phase 2.3 – Multi-GPU Worker Runtime

- ein Worker pro GPU
- Compute Stream
- Copy Stream
- Events
- NUMA-nahe Host-Allokation
- P2P berücksichtigen
- zentraler Scheduler

## 14. Phase 2.4 – Fused KV Path

- quantisierte KV-Pages
- Dequantisierung on-the-fly
- möglichst keine vollständige temporäre FP16-Kopie
- CUDA Graphs
- gebatchte Page-Operationen
- Kernel-Fusion erst nach Telemetriebeweis

## 15. Anti-Drift-Regeln

Nicht in den Runtime-Kern aufnehmen, nur weil es technisch möglich ist.

Eine neue Funktion muss mindestens eines verbessern:

```text
Token/s
Kontextkapazität
Speicherverbrauch
Stabilität
Bedienbarkeit
```

Agenten, Cloud-Orchestrierung, fachfremde Whitepaper-Mechanismen und dekorative Zusatzfunktionen gehören nicht in den Inferenzpfad.

## 16. Produktdefinition am Ziel

```text
┌──────────────────────────────────────┐
│          LLAMA AUTOPILOT            │
├──────────────────────────────────────┤
│ Model: Qwen / Llama / Gemma / ...   │
│                                      │
│ Profil: Auto Sweetspot               │
│                                      │
│ gelernt: JA                          │
│ Decode: 32.2 tok/s                   │
│                                      │
│             START                    │
└──────────────────────────────────────┘
```

Der Nutzer darf alle Details öffnen. Er muss sie nicht manuell beherrschen.
