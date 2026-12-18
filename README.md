# SD Comic Ext - lokale Anpassung 1.0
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
