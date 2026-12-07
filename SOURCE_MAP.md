# Herkunft und Rollen der konsolidierten Architektur

## Autoloader → Produktkern

Der vorhandene Autoloader bleibt die funktionale Basis von **Llama Autopilot**: GGUF-Reader, Hardwareerkennung, llama.cpp-Suche, Capability-Probing, Speicherplanung, WebUI und Start-/Recovery-Logik.

v1.3 erweitert genau diesen Kern um automatisches First-Use-Lernen und persistentes Modellgedächtnis. v1.3.1 ergänzt davor einen realen Memory-Fit-Sockel und erweitert die statische Suchlogik. Es entsteht kein zweites Startprogramm.

## Maestro → spätere native Runtime-Ideen

Maestro wird nicht als separates Endprodukt oder alter Daemon mitgeliefert. Brauchbare Architekturideen – persistenter Ressourcenmanager, GPU-Worker, RAM-Mapping und Scheduling – sind im Projektplan für die native Phase 2 reserviert.

## KV-Prime → späteres internes KV-Subsystem

Übernommen wird das Prinzip eines paged/quantisierbaren KV-Caches. Die alte Whitepaper-Implementierung wird nicht als fertig behauptet. v1.3.1 nutzt weiterhin reale llama.cpp-KV-Funktionen und misst deren Nutzen. Der native KV-Prime-Rebuild folgt erst nach Telemetrie und Runtime-Grundlage.

## JIT-Arbeit → Messmethodik

Übernommen wurde das methodische Prinzip: reale Wiederholungsmessungen, Median statt Einzelwert und keine Übernahme kleiner, nicht belastbarer Gewinne.

## v1.3 – Automatic Model Learning

Neu entwickelt wurden:

- pfadunabhängige GGUF-Inhaltssignatur,
- automatische Migration alter v1.2-Tuningprofile,
- automatische tiefe Einmessung beim ersten Modellstart,
- automatischer Serverstart nach erfolgreicher Messung,
- dauerhafte Wiederanwendung des Sweetspots,
- alte Profile als Seed nach llama.cpp-Buildwechsel,
- erweiterte MTP-Erkennung,
- adaptive MTP-Tiefensuche,
- Joint Refinement nach Feature-Gewinn,
- MTP-Output-Invarianz als Auswahlbedingung.

## v1.3.1 – Robust Static Autotuner

Neu entwickelt wurden:

- reale Load-Stability-Phase vor Speed-Tuning,
- MoE-/Dense-Capacity-Recovery,
- llama.cpp Auto-Fit als gemessener Kandidat,
- exakte Wiederherstellung expliziter OFF-Zustände,
- breitere Suche über Batch/uBatch/Threads/ROW+TENSOR-Split/Main-GPU/NUMA/mmap/repack/op-offload,
- MTP `n_max` × `p_min` bis in höhere Draft-Tiefen,
- zweiter Feature-Interaktions-Sweep und globales Joint Refinement,
- fünfteilige Gewinnerbestätigung und rauschabhängige Mindestverbesserung,
- unveränderliche Original-Baseline und Gewinner-Provenienz.

Diese Version bleibt bewusst oberhalb von llama.cpp. Es gibt noch keinen eigenen KV-/Expert-Streaming-Pfad.

## Nicht übernommen

FerroFlux, PROMETHEUS und VCR sind keine Runtime-Abhängigkeiten von Llama Autopilot.

## v1.3.2.1 – Context Curve / Runtime Guardian

Neu entwickelt wurden:

- kontextgrößenspezifische Profilkeys und persistente Kontextkurven,
- Wiederverwendung des tiefen v1.3.1-Tuners pro Kontextanker,
- Laufzeitwahl eines gelernten Kontextprofils anhand echter Eingabetokens,
- Rücklernen realer Prompt-/Decode-Timings,
- stabiler öffentlicher API-Port vor einem intern wechselbaren llama-server,
- Completion Guardian gegen künstliche Outputlimits,
- automatische Zusammenführung nicht-streamender Length/Truncation-Fortsetzungen.

KV-Prime bleibt weiterhin die **nächste native Speicherstufe**, nicht Bestandteil von v1.3.2. Die neue Kontext/TPS-Kurve liefert dafür erstmals eine klare Baseline über mehrere Kontextgrößen.
