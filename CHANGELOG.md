# Changelog

## v1.3.2.1 – Max-Context Start Hotfix

- **Keine erneute Einmessung erforderlich:** vorhandene v1.3.2-Kontextprofile werden unverändert weiterverwendet.
- Ohne manuell gesetzten Kontext startet Autopilot jetzt standardmäßig mit dem **größten bereits gemessenen Kontextprofil**.
- Der Sweetspot genau dieser Kontextgröße wird vollständig wiederhergestellt (uBatch, Batch, MTP, Flash, KV, Split usw.).
- Beispiel: Sind 262.144 Token bereits erfolgreich gemessen, startet dasselbe Modell beim nächsten Start direkt mit `-c 262144` und dem gespeicherten 262k-Sweetspot.
- Manuell gesetzter Kontext hat weiterhin Vorrang.
- Der Completion Guardian und das Laufzeitlernen bleiben unverändert aktiv.

## v1.3.2 – Context Sweetspots / Runtime Optimizer / Completion Guardian

- Kontextgröße ist jetzt eine eigene Tuning-Dimension: pro Modell/Hardware/llama.cpp-Build/Profil können mehrere Kontext-Sweetspots gespeichert werden.
- Einmalige **Kontext-Kurve** für vollständig CUDA-residente Modelle; sinnvolle Kontextanker werden aufsteigend tief eingemessen, bis ein stabiler CUDA-Punkt nicht mehr erreichbar ist.
- Nachbar-Kontextprofile dienen als Seed, dürfen die feste Ziel-Kontextgröße aber nicht überschreiben.
- Persistenzschema auf v4 erweitert; Kontextprofile bleiben beim späteren Start erhalten.
- Neuer lokaler **Completion Guardian** hält den öffentlichen API-Port stabil, während llama-server intern auf einem separaten Port läuft.
- Vor Chat-Completions kann `/v1/chat/completions/input_tokens` zur tatsächlichen Eingabetokenzahl genutzt werden; Eingabe + Antwortreserve bestimmen das passende gespeicherte Kontextprofil.
- Runtime-Hot-Switch zwischen bereits gelernten Kontextprofilen an Anfragegrenzen; Upshift sofort, Downshift mit Hysterese.
- Reale Prompt-/Decode-Timings werden je Kontextprofil als Laufzeit-Samples gespeichert; Median der jüngsten Samples wird als Runtime-Leistung geführt.
- Antwortreserve lernt aus realen Ausgabelängen (90%-Quantil + Puffer), damit lange reale Antworten zukünftige Kontextwahl automatisch nach oben verschieben.
- Eingaben, die selbst das größte gelernte CUDA-Kontextfenster überschreiten, werden explizit als Kapazitätsfehler gemeldet statt still gekürzt.
- `max_tokens`, `max_completion_tokens` und `n_predict` werden im Unlimited-Modus nicht mehr als stille Ausgabelimits an llama-server weitergereicht; Responses-Limits werden entfernt.
- Nicht-streamende Chat-Antworten mit `finish_reason=length` bzw. `truncated=true` werden automatisch fortgesetzt und zu einer Antwort zusammengeführt.
- Falls die Sicherheitsobergrenze der Recovery-Fortsetzungen erreicht wird, markiert Autopilot die Antwort explizit als `autopilot_incomplete` statt still abzuschneiden.
- UI: „Kontext-Kurve einmessen“, gespeicherte Kontext-TPS-Kurve, Guardian-Status, Laufzeitwert und neue Runtime-/Guardian-Einstellungen.
- Kommandoanzeige zeigt bei aktivem Guardian den tatsächlichen internen llama-server-Port.
- Guardian wird bei Programmende sauber beendet.
- Neue Regressionen für kontextabhängige Profilwahl, Unlimited-Output-Rewrite, Runtime-Samples und automatische Truncation-Fortsetzung.

## v1.3.1 – Robust Autotuner / Memory-Fit / Extended Search

- Vor jeder Geschwindigkeitsoptimierung sucht Autopilot jetzt zuerst einen **stabil ladbaren Speicher-Sockel**. Ein nicht startendes 122B-Modell beendet damit nicht mehr pauschal das gesamte Tuning.
- Kapazitäts-Recovery für MoE: zusätzliche `--n-cpu-moe`-Stufen, kleinere uBatch-Werte und kombinierte Recovery-Kandidaten.
- Kapazitäts-Recovery für Dense/Fallback: weniger GPU-Layer als abgestufte Notlösung statt sofortigem Gesamtfehler.
- `--no-repack` wird als Recovery-/Performance-Kandidat genutzt, wenn der konkrete llama.cpp-Build es anbietet.
- llama.cpp **Auto-Fit** kann jetzt selbst als gemessene Platzierungsstrategie antreten. Dabei werden explizite `ngl`/MoE-/Tensor-Split-Vorgaben bewusst weggelassen, damit `--fit` tatsächlich arbeiten kann; `--fit-target` 1024/1536/2048 MiB wird gemessen.
- Exakte Profil-Wiederherstellung für Flash Attention: ein gemessenes `flash_attn=false` wird mit `--flash-attn off` reproduziert statt auf den Build-Default zurückzufallen.
- Feste **Original-Baseline** pro Modell/Hardware/Build/Profil; spätere Nachmessungen erhalten zusätzlich eine Sitzungs-Baseline, können den Langzeitgewinn aber nicht künstlich vergrößern.
- Gewinner-Herkunft wird gespeichert (`winner_label`, bestätigt/gemessen, best_seen, Messrauschen, notwendige Mindestverbesserung).
- Tiefe Suche erweitert: Batch, zusätzliche uBatch-Stufen, feinere Multi-GPU-Splits, CPU-Decode-Threads und CPU-MoE-Grenze.
- `--split-mode tensor` wird bei vollständig GPU-residenten Multi-GPU-Modellen als **experimenteller** realer Kandidat gemessen, sofern der Build ihn anbietet.
- `--split-mode row` wird zusätzlich mit den möglichen `--main-gpu`-Varianten vermessen; gespeicherte Main-GPU-Werte werden exakt reproduziert.
- Nach der ersten Feature-/MTP-Runde erfolgt ein zweiter Feature-Interaktions-Sweep auf dem globalen Gewinner, damit Kombinationen wie MTP + Flash AUS oder MTP + anderer KV-Typ nicht durch reine Einzeltests übersehen werden.
- CPU-Offload-Kandidaten können `--no-mmap`, NUMA `distribute`/`isolate` und `--no-op-offload` real vergleichen, wenn die Flags verfügbar und relevant sind.
- MTP-Suche stark erweitert: `n_max` 1–4 als Sockel, anschließend `--spec-draft-p-min` 0.25/0.50/0.80 und Interaktionskandidaten bis `n_max=16`, sofern der Build das anbietet.
- Nach MTP/Flash/KV/Placement erfolgt ein erneuter lokaler Koordinatenabstieg für uBatch, GPU-Split und MoE-Offload-Grenze.
- Der finale Gewinner wird in der tiefen Suche mit einer längeren 5-Run-Serie bestätigt; die Auswahl berücksichtigt die beobachtete Median-Abweichung statt nur einer festen Prozenthürde.
- Neue Hardwareerkennung für Anzahl CPU-Sockel als Voraussetzung für sinnvolles NUMA-Tuning.
- Tuningprofil-Schema v3.
- Neue Regressionen: explizites Flash-AUS, 122B-artige MoE-Load-Recovery sowie unveränderliche Original-Baseline/Gewinner-Provenienz.

## v1.3.0 – Automatic Model Learning

- Neue Modelle werden beim ersten normalen Serverstart automatisch tief eingemessen.
- Nach erfolgreicher Einmessung startet Autopilot den Inferenzserver selbstständig mit dem Gewinner.
- Derselbe Modell/Hardware/Build/Profil-Sweetspot wird danach automatisch wiederverwendet; keine erneute Messung bei jedem Start.
- Pfadunabhängiger Modellfingerprint über schnelle Inhaltsstichproben je GGUF-Shard.
- Automatische Migration passender v1.2.x-Tuningprofile auf das v1.3-Schlüsselschema.
- Ältere v1.3-Profile desselben Modells/Hardware können nach llama.cpp-Buildwechsel als Mess-Seed dienen.
- MTP-Erkennung erweitert: GGUF-Metadaten (`*.nextn_predict_layers`), Tensorhinweise und Namensfallback.
- Adaptive MTP-Suche: 1–3, bei weiter steigendem Randgewinner automatisch bis maximal 6.
- Joint Refinement: nach Feature-Gewinn werden uBatch und Zwei-GPU-Split erneut auf dem Gesamtgewinner vermessen.
- Bereits gespeicherter Sweetspot bleibt bei manueller Nachmessung selbst ein Kandidat und kann nicht einfach vergessen werden.
- Deterministische Output-Signatur für MTP: abweichende MTP-Referenzausgaben werden nicht als automatischer Performance-Gewinner gewählt.
- UI: neue Option „Neue Modelle beim ersten Start automatisch tief einmessen“ und Startzustand „Einmessen & starten“.
- Tuningprofil-Schema v2 mit Modell-, Hardware- und Build-Fingerprints sowie Herkunftsdaten.

## 1.2.4

- Tuner wartet jetzt auf echte Modellbereitschaft (`/health` bzw. `/v1/health`) statt nur auf einen geöffneten TCP-Port.
- HTTP 503 `Loading model` wird korrekt als Ladephase behandelt und nicht mehr als fehlende Completion-API.
- Fallback für ältere Builds ohne Health-Endpunkt über `/v1/models` bzw. einen 1-Token-Completion-Probe.
- Benchmark-Server übernimmt wieder `--jinja`, damit Tuning und normaler Server denselben Chat-Template-Pfad verwenden.
- Inferenz-Probe priorisiert `/v1/chat/completions`, danach `/completion` und `/v1/completions`.
- API-Fehler zeigen jetzt HTTP-Status und Serverantwort statt der pauschalen Meldung „Completion-API nicht erreichbar“.
- Neuer Regressionstest simuliert exakt den realen Fall: Port ist bereits offen, `/health` liefert zunächst 503, erst später 200.

## 1.2.3

- Auto-Tuner übernimmt jetzt dieselben gelernten Binary-Workarounds wie der normale Serverpfad.
- Insbesondere wird ein gespeichertes `--fit off` auch auf temporäre Benchmark-Server angewandt.
- Erkennt der Tuner selbst einen abrupten Abbruch während `fitting params to device memory`, startet er den Kandidaten einmalig mit `--fit off` neu und merkt sich den erfolgreichen Workaround.
- Bei komplett fehlgeschlagenen Messungen zeigt die UI jetzt den ersten konkreten Fehler statt nur „Keine Konfiguration konnte erfolgreich gemessen werden“.
- Fehlgeschlagene Kandidaten werden inklusive Fehlergrund in der Tuning-Karte sichtbar.
- Regressionstest `tuner_reuses_and_learns_fit_off` ergänzt.

## v1.2.2 – Tuning Auto-Stop / UI Fix

- Schnell messen und Tiefer tunen bleiben bei laufendem Inferenzserver anklickbar.
- Beim Tuning stoppt Autopilot den laufenden Server automatisch und übernimmt die temporären Ports selbst.
- Die Oberfläche erklärt diesen Übergang sichtbar statt Schaltflächen kommentarlos zu deaktivieren.
- Start/Stop wird während eines aktiven Tuning-Laufs gegen konkurrierende Starts gesperrt.
- Regressionstest für Server → Auto-Tuning-Übergang ergänzt.

## v1.2.2 – Crash-Safe Recovery

- realen zweiten Fehlerfall aus dem RTX-6000-Lauf behandelt: alternativer CUDA-Build beendet sich bereits bei `fitting params to device memory`
- einmaliger automatischer Wiederholungsversuch mit `--fit off`, sofern der konkrete Build dieses Flag anbietet
- erfolgreicher `--fit off`-Workaround wird pro Hardware + Treiber + Binary-Fingerprint gelernt und künftig sofort verwendet
- abruptes Ende während Device-Memory-Fitting wird als eigene Fehlerklasse erkannt und kann die GPU-Binary-Fallback-Kette fortsetzen
- ältere/ungeeignete Builds mit explizit nicht unterstützter Modellarchitektur werden automatisch übersprungen
- persistente Serverlogs unter `%APPDATA%\llama-autopilot\logs` ergänzt
- globale Python- und Thread-Crashlogs ergänzt
- Serverstarts besitzen nun eine Launch-Generation, damit alte Pump-/Health-Threads nach einem Fallback keinen neuen Prozessstatus überschreiben
- Windows-Rückgabecodes werden bei nativen Abstürzen zusätzlich hexadezimal dargestellt
- UI zeigt bei klassifizierten Startfehlern den Pfad des persistenten Logs an

## v1.2.0 – CUDA Doctor & GPU-Build-Recovery

- CUDA/PTX-Toolchain-, GPU-Architektur- und Treiberfehler als eigene Fehlerklasse ergänzt
- automatische GPU-Binary-Fallback-Kette; kein stiller CPU-Fallback
- fehlgeschlagene Binaries werden pro Hardware + NVIDIA-Treiber + konkreter Binary-Datei gemerkt
- Cache invalidiert sich automatisch nach Treiberwechsel oder Austausch/Neubau der Binary
- NVIDIA-Treiber, CUDA-API und Compute Capability in der Oberfläche sichtbar
- CUDA-ARCHS aus `llama-server --version` werden erkannt, sofern der Build sie ausgibt
- klarer CUDA-ARCH-Mismatch kann vor dem teuren Modellladen vermieden werden
- Auto-Tuner kann nach CUDA-Build-Fehler selbst auf ein alternatives GPU-Binary wechseln
- UI zeigt bekannte inkompatible Binaries und den CUDA-Diagnosezustand
- Regressionstest für den real beobachteten `unsupported toolchain`-Fehler und automatischen Fallback ergänzt
- bestehende Sweetspot-/GGUF-/Speicherplan-Funktionen unverändert weitergeführt

### Noch nicht enthalten

- eigener KV-Prime Page-Manager im llama.cpp-Tokenpfad
- pinned-RAM KV-Streaming
- native GPU-Worker/CUDA-Streams
- NUMA-Allocator
- eigene CUDA-Kernel

## v1.1.0 – Adaptive Sweetspot

- vorhandenen Autoloader-Kern übernommen und nicht ersetzt
- realen Black-Box-Autotuner ergänzt
- uBatch- und Zwei-GPU-Split-Suche
- kombinierte Koordinatensuche statt nur isolierter Kandidaten
- tiefe Suche für Flash Attention, Q8-KV, MTP und Host-KV, sofern unterstützt
- Messung über temporären lokalen llama-server
- Warm-up + mehrere Runs + Median
- 2-%-Schwelle gegen Messrauschen
- persistente Profile pro Hardware/Modell/Build/Betriebsprofil
- gelernte Profile automatisch anwendbar und löschbar
- NVIDIA-Topologieanzeige
- Max-Context-Host-KV über vorhandenes `--no-kv-offload`
- Performance-Parameter während Tuning gegen widersprechende manuelle Einstellungen gesperrt
- keine externen Python-Abhängigkeiten hinzugefügt

### Noch nicht enthalten

- eigener KV-Prime Page-Manager im llama.cpp-Tokenpfad
- pinned-RAM KV-Streaming
- native GPU-Worker/CUDA-Streams
- NUMA-Allocator
- eigene CUDA-Kernel
