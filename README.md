# SD Comic Ext - Photo Story 1.4.1

## Neu in Version 1.4.1

Regional Prompter und ADetailer übernehmen Steps, Sampler und Scheduler aus Photo Story. Die A1111-Konsole zeigt die Werte und CFG pro Panel an und warnt bei Abweichungen.

## Neu in Version 1.4

Regional Prompter ist im Tab **Photo Story 1.4.1** integriert. Bestehende Drehbücher beginnen mit der Besetzung **Frei** und behalten ihre bisherigen Prompts.

1. Nur eine Kopie von sd-comic-ext im A1111-Ordner extensions aktiv lassen. Sicherungen außerhalb ablegen. Für zwei Figuren die Erweiterung [Regional Prompter](https://github.com/hako-mikan/sd-webui-regional-prompter) aktivieren. A1111 neu starten und das Browserfenster neu laden.
2. Unter **Figuren A und B für alle Seiten** Aussehen und Standardkleidung eintragen. Im globalen Prompt Stil und Licht beschreiben.
3. Pro Panel die gemeinsame Szene eintragen. **A** oder **B** zeigt eine Figur ohne Regional Prompter. **A | B** stellt A nach links und B nach rechts. Bei **B | A** ist die Reihenfolge umgekehrt. Bei **Frei** bleiben die Figurenfelder unberücksichtigt.
4. Unter **Aktionen, Kleidung und Regional Prompter** die Pose je Figur beschreiben. Die Aktion steht an erster Stelle im Figurenprompt. Leere Kleidungsfelder übernehmen den Standard. Der Regler steuert den Anteil links. Seiten tauschen spiegelt die Aufteilung und behält die Aktionen bei den Figuren. Innerhalb einer Seite lassen sich die Einstellungen vom vorherigen Panel übernehmen.
5. Mit **Drehbuch übernehmen** die zusammengesetzten Bildprompts kontrollieren. Für Paare erzeugt Photo Story automatisch zwei BREAK-Trenner und setzt Matrix, Columns und Use common prompt. Keine Trenner selbst eingeben. Für figurenspezifische LoRA-Tags Latent wählen. Die vier globalen LoRA-Felder bleiben gemeinsam.
6. **Generate** rendert das einzelne Panel. Für die sitzende und stehende Figur zuerst full_body, 1216 x 832 und 60 Prozent links probieren. Regional Prompter verteilt die Texte räumlich. Die Pose hängt vom Modell ab.

Die Anbindung erwartet 20 Regional-Prompter-Felder und den Metadateneintrag RP Active. Die Bedienelemente im normalen txt2img-Tab müssen nicht eingestellt werden. Speichern und Laden erfolgen wie bisher über das Comic-Drehbuch. Der klassische Comic-Renderer nutzt die neuen Figurenfelder nicht.

## Neu in Version 1.3

- Auto bevorzugt für normale Sprechblasen das obere Bilddrittel. Deutlich ruhigere Flächen weiter unten bleiben möglich.
- Bei Generate Panels aktualisiert der Browser die Vorschauen der sichtbaren Seite während des Laufs. Nach dem Update A1111 vollständig neu starten und das Browserfenster neu laden.
- ↙ Letzter Lauf ersetzt die aktuellen Eingaben durch den zuletzt generierten Stand. Ungespeicherte Änderungen vorher sichern. Der Stand wird ab 1.3 nach jedem erfolgreichen Panel lokal in `comics/.photo-story/last-run.json` ersetzt. Der Ordner ist für alle Nutzer derselben A1111-Instanz gemeinsam. Die Datei enthält auch die Prompts. Die Bilder bleiben im jeweiligen Story-Ordner. Der Checkpoint wird zum Vergleich gespeichert und nicht automatisch gewechselt.

## Neu in Version 1.2

Nach dem Update A1111 komplett neu starten und das Browserfenster neu laden. Vorher ungespeicherte Drehbücher sichern.

- Photo Story zeigt den aktuellen Sampling-Schritt über der aktiven Bildvorschau und in einer gemeinsamen Anzeige. Bei Hires.fix und ADetailer kann ein weiterer Durchlauf beginnen. Die Prozentzahl gilt für den laufenden Durchlauf. Die Anzeige benötigt das lokale A1111-JavaScript.
- Dialogue eintragen und Vorschau aktualisieren wählen. Das Originalbild bleibt unverändert. Text in Vorschau blendet die Beschriftung beim nächsten Aktualisieren ein oder aus. Assemble Pages berücksichtigt die Texte immer.
- Normale Sprechblasen passen sich dem Text an. Auto bevorzugt Bereiche mit wenig Kontrast und Kanten. Es gibt keine Gesichtserkennung. Bei Bedarf eine der neun Positionen wählen, Breite und Schriftgröße anpassen. Zuschnitt und Position können beim Seitenexport von der Einzelansicht abweichen. Andere Stile, Drehungen und manuelle Verschiebungen verwenden den klassischen Renderer.

Im Tab **Comic Generator > Photo Story 1.4** pro Geschichte einen eigenen kurzen Titel wählen. Die ersten 20 Zeichen bestimmen den Ausgabeordner. Unterschiedliche Geschichten brauchen unterschiedliche Ordner.

1. Layout und Profil wählen. Standard verwendet 1024 x 1024, 20 Steps, CFG 6. Die Profile setzen Größe, Steps, CFG, ADetailer und Hires.fix. Sampler und Scheduler bleiben wählbar.
2. Globalen Bildstil und bis zu vier LoRAs einstellen. Jede Zeile hat eine Checkbox, ein Gewicht von -1 bis 2 in 0,05-Schritten und ein optionales Triggerwort. Nach Modellwechsel die Modellanzeige aktualisieren.
3. Pro Panel Scene, Shot type, Dialogue und Caption eintragen. Generate nutzt den angegebenen Seed. Bei -1 wird ein Seed gewählt und nach erfolgreichem Rendern eingetragen. Regenerate würfelt neu, sofern der Seed frei ist. Bild sperren schützt das Bild im neuen Tab auch bei Einzelgenerierung.
4. Generate Panels erzeugt alle freien Panels aller Seiten erneut. Assemble Pages fügt Dialoge und Erzählertexte ein und schreibt PNG, PDF und CBZ nach comics/<Titel>/assembled. Einzelbilder liegen unter comics/<Titel>/pages.
5. Die Eingaben gehen beim Generieren, Blättern, Zusammenstellen oder mit Drehbuch übernehmen in den Comic-Editor. Vor dem Verlassen des Tabs übernehmen. Dauerhaft speichern über Comic > Script Editor / JSON > Save Script mit eigenem Dateinamen. Laden über Load Selected, dann Photo Story > Aus Comic laden. Nach Änderungen im Font Editor ebenfalls Aus Comic laden. Dabei werden noch nicht übernommene Eingaben der Photo Story ersetzt.

Photo Story verwendet für txt2img einen leeren negativen Prompt. Globale LoRAs, Bildsperren, Scheduler und Seed-Verhalten gelten für den neuen Tab. Der alte Comic-Generator arbeitet mit seiner bisherigen Logik. Spezialfunktionen älterer Drehbücher wie Charakter-LoRAs, Kandidaten und img2img werden im neuen Tab nicht ausgewertet. Für solche Projekte beim alten Tab bleiben. Bei installiertem ADetailer kann das Profil Qualität Gesichter nachbearbeiten. Hires.fix verwendet Latent mit Faktor 1,5. Mit Gradio-Warteschlange zeigt die Fortschrittsanzeige nach dem ersten Panel eine Zeitschätzung, ohne Warteschlange nur den Abschlussstatus.

Getestet mit Gradio 3.41.2 und simuliertem A1111-Backend. Echter GPU-Betrieb, LoRA-Wirkung und ADetailer sind vor Ort zu prüfen.

## Basis und Installation (1.0)
Basis https://github.com/Graceus777/sd-comic-ext Commit 6ac9988b5250ac485fed57911ac5e09ab5476760 (MIT, siehe LICENSE).
UPSTREAM.md beschreibt das Original. Dessen Installationsanleitung hier nicht verwenden.

1. A1111 beenden. Vorhandenes sd-comic-ext komplett aus extensions heraus verschieben und als Sicherung behalten.
2. ZIP in stable-diffusion-webui/extensions entpacken. Prüfen, dass sd-comic-ext/scripts/comic_tabs.py direkt darunter liegt. Keine zweite Kopie aktiv lassen.
3. Normal starten. Comic Generator öffnen. Unter Comic eine Vorlage auswählen, Validate & Preview testen. Für lokale Bilder A1111 verwenden.
4. Zum Entfernen A1111 beenden und den neuen Ordner aus extensions verschieben. Vorher eigene Projekte sichern.

Kein install.py, keine Paketänderungen durch den Installer. Vorhandene Paketkonflikte werden nicht repariert.
Freistellung entfällt. Alte composite-Anforderungen nutzen reguläre Generierung. Separate Kommandozeilenprogramme nach comic_cli verschoben, damit A1111 sie nicht als WebUI-Skripte lädt.
Optionale Movie- und externe Backend-Funktionen sind unverändert und können weitere Programme oder Server benötigen.
Geprüft mit den enthaltenen Tests für Seitenaufbau und Beschriftung. Kein Live-Test mit A1111 oder GPU.
