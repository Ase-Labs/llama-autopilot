# Llama Autopilot v1.3.2.1 – Build Report

Build date: 2026-08-12

## Zweck

Hotfix für die Startpolitik von v1.3.2. Bereits gemessene Kontext-Sweetspots werden **nicht neu eingemessen**. Ohne manuelle Kontextvorgabe wird das größte vorhandene Kontextprofil gewählt und dessen gespeicherter Sweetspot exakt angewendet.

## Änderung

- neue Standardpolitik `start_context_policy = max_confirmed`
- Profilwahl beim normalen Start: größter vorhandener gemessener Kontext
- Kontextgröße wird zusätzlich explizit aus der Profilidentität gesetzt, auch bei älteren gespeicherten Overrides ohne `ctx`-Feld
- manuelle Kontextvorgaben behalten Vorrang
- vorhandene `tuning_profiles.json` aus v1.3.2 bleibt kompatibel; keine Löschung und keine Neumessung

## Verifikation

- Python-Kompilierung: PASS
- neue gezielte Regression `default_start_uses_largest_measured_context_without_retune`: PASS
- Regression simuliert zwei vorhandene Profile (32.768 @ 42,5 t/s und 262.144 @ 40,0 t/s) und bestätigt, dass der erzeugte Startbefehl `-c 262144` sowie den 262k-uBatch übernimmt.

Die komplette historische Testsuite wurde für diesen kleinen Hotfix nicht erneut vollständig durchlaufen; der neue Startpfad wurde gezielt isoliert geprüft.
