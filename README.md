# Restaurant Analysis using Computer Vision

Ein Restaurant-Analysesystem mit **YOLO11 + Python**: vom rohen Überwachungsvideo bis zum
Live-Dashboard im Browser, das weiß, **welche Tische belegt sind, von wie vielen Gästen und
wie lange**. Kein eigenes Training nötig – es werden die vortrainierten YOLO11-Modelle verwendet.

Inspiriert vom Kurs *„Restaurant Analysis using Computer Vision – Full Course“* (Murtaza's Workshop).
Der Code hier ist eine eigenständige Umsetzung derselben Idee und Kapitelstruktur.

![Stack](https://img.shields.io/badge/Python-3.10+-blue) ![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-purple) ![FastAPI](https://img.shields.io/badge/FastAPI-Dashboard-teal)

---

## Funktionen

- Personenerkennung mit YOLO11, Filter nach Klasse, Konfidenz und Überlappung
- Doppelte Boxen entfernen (IoU + „Box in Box“)
- Tische als Polygone im Kamerabild markieren
- Tisch gilt erst nach einigen Sekunden als belegt (Vorbeilaufen zählt nicht) und erst nach
  einigen Sekunden Leere als frei (kurz verdeckt zählt nicht)
- **Kellner ignorieren**: Sitzen/Stehen über Pose-Keypoints (Hüfte, Knie, Knöchel)
- Gäste pro Tisch, **geglättet** (häufigster Wert im Zeitfenster, „locked count“)
- Timer pro Besuch, Protokoll mit Start, Ende, Dauer, Gästezahl
- **Browser-Dashboard** (Handy/Laptop im selben WLAN): Live-Video, Kennzahlen,
  Grundriss mit belegten Plätzen, Stunden-Verlauf, letzte Besuche
- **SQLite**-Datenbank mit Verlauf, **Einstellungsseite** mit Tisch-Editor im Browser

## Projektstruktur

```
├── main.py                   Startpunkt (Dashboard, Tische, Tests, Lernschritte)
├── config.json               Videoquelle, Modelle, Schwellwerte, Tische
├── rcv/                      Kern-Bibliothek (wiederverwendbare Klassen)
│   ├── config.py             Config, TableConfig
│   ├── geometry.py           Box, Polygon
│   ├── video.py              VideoSource
│   ├── detection.py          PersonDetector, DuplicateFilter, PostureClassifier, Person
│   ├── tables.py             Table, TableManager, CountSmoother, Visit, TableState
│   ├── analyzer.py           RestaurantAnalyzer (komplette Pipeline)
│   ├── render.py             Renderer, Window, Color
│   ├── step.py               VideoStep (Basisklasse der Lernschritte)
│   └── streaming.py          FrameBuffer, BackgroundWorker (Video im Browser)
├── phase1/                   1.1 – 1.4  Python-Grundlagen
├── phase2/                   2.1 – 2.7  Tisch-Logik
├── phase3/                   3.1 – 3.3  Browser-Grundlagen
├── app/                      3.4 Komplettes Dashboard
│   ├── server.py             FastAPI-App (create_app)
│   ├── engine.py             Engine – Analyse im Hintergrund-Thread
│   ├── db.py                 Database – SQLite
│   └── static/               index.html, settings.html, style.css
├── tools/mark_tables.py      TableMarker – Tische per Mausklick markieren
├── Dockerfile, docker-compose.yml, docker/entrypoint.sh   Docker
├── .github/workflows/ci.yml  Tests + Docker-Build bei jedem Push
├── .run/                     fertige PyCharm-Startkonfigurationen
├── tests/                    test_logic.py (ohne YOLO), e2e_yolo.py (echtes YOLO)
└── videos/                   hier kommt restaurant.mp4 hin (nicht im Repo)
```

## Architektur

> **Sicherheit, Skalierung und Ausbauplan (1.000 → 100.000+ Benutzer):** siehe [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md). Die aktuelle Version hat noch keinen Login und ist nur für den Betrieb im lokalen Netz eines Pilotkunden gedacht.

Der Code ist objektorientiert aufgebaut: Jede Klasse hat genau eine Aufgabe, und alle
Klassen sind mit englischen Docstrings, Kommentaren und Type-Hints dokumentiert.

```
VideoSource ──frame──▶ RestaurantAnalyzer ──────────────────────────────▶ FrameResult
                         │
                         ├─ PersonDetector     YOLO11 → list[Person]
                         ├─ DuplicateFilter    doppelte Boxen entfernen
                         ├─ PostureClassifier  sitzt / steht (Pose-Keypoints)
                         └─ TableManager       Personen → Tische
                              └─ Table         Zustand + CountSmoother + Visit
```

| Klasse | Aufgabe |
|---|---|
| `Config` | lädt, prüft und speichert `config.json` |
| `VideoSource` | Datei, Webcam oder Stream; liefert Bilder und Zeitstempel |
| `PersonDetector` | YOLO-Modell, gibt nur Personen zurück |
| `DuplicateFilter` | entfernt doppelte Boxen (IoU, Box-in-Box) |
| `PostureClassifier` | erkennt Sitzen/Stehen aus Hüfte, Knie, Knöchel |
| `Table` | Zustandsautomat `frei → wartet → belegt → geht? → frei` |
| `CountSmoother` | stabile Gästezahl (häufigster Wert im Zeitfenster) |
| `TableManager` | ordnet Personen den Tischen zu, aktualisiert alle Tische |
| `RestaurantAnalyzer` | verbindet alles zu einer Pipeline |
| `Renderer` / `Window` | zeichnet Ergebnisse, zeigt das Fenster |
| `VideoStep` | Basisklasse: jeder Lernschritt implementiert nur `process()` |
| `Engine` / `Database` | Hintergrund-Analyse und SQLite für das Dashboard |

Der `RestaurantAnalyzer` bekommt den Detector von außen übergeben (Dependency Injection).
Deshalb laufen die Tests mit einem simulierten Detector, ohne YOLO und ohne Grafikkarte.

## Installation

Voraussetzung: **Python 3.8 oder neuer** (empfohlen 3.11 / 3.12 – Python 3.8 bekommt seit Oktober 2024
keine Sicherheitsupdates mehr). Getestet wird automatisch mit 3.8 und 3.12.

```bash
git clone https://github.com/frajahmed/Restaurant-Analysis_using-Computer-Vision.git
cd Restaurant-Analysis_using-Computer-Vision
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Die YOLO-Gewichte (`yolo11n.pt`, `yolo11n-pose.pt`) lädt Ultralytics beim ersten Start automatisch herunter.
Mit NVIDIA-GPU vorher die passende PyTorch-Version von pytorch.org installieren – deutlich schneller.

## Am einfachsten (Windows): Doppelklick

Im Projektordner im Windows-Explorer doppelt anklicken:

| Datei | Was passiert |
|---|---|
| `START_1_Tests.bat` | Tests – am Ende muss „11 Tests bestanden.“ stehen |
| `START_2_Personen_zaehlen.bat` | Fenster mit erkannten Personen (mit `Q` schließen) |
| `START_3_Dashboard.bat` | Dashboard – der Browser öffnet sich von selbst |

Gibt es noch kein Video, wird automatisch ein Testvideo erzeugt. Die Dateien benutzen die `venv` im
Projektordner, falls vorhanden, sonst das installierte Python.

## Mit PyCharm starten

1. **File → Open** → den Projektordner öffnen (den Ordner, in dem `main.py` liegt).
2. **Interpreter:** unten rechts in der Statusleiste den Python-Interpreter wählen
   (z.B. die `venv` im Projektordner), dann im Terminal `pip install -r requirements.txt`.
3. Oben rechts im Auswahlmenü stehen fertige Startkonfigurationen (Ordner `.run/`) –
   auswählen und auf ▶ klicken:

| Konfiguration | Was passiert |
|---|---|
| **1 Dashboard** | Dashboard starten → die Adresse aus der Ausgabe öffnen (http://localhost:8000, oder 8001 usw., wenn 8000 schon belegt ist) |
| **2 Tests** | 11 Logik-Tests, ohne Video |
| **3 Testvideo erstellen** | erzeugt `videos/restaurant.mp4` aus Beispielfotos (falls noch kein Video da ist) |
| **4 Tische markieren** | Tische mit der Maus ins Videobild zeichnen |
| **Schritt 1.3 / 2.4 / 2.7** | einzelne Lernschritte im OpenCV-Fenster (mit `q` schließen) |

Andere Schritte: eine Konfiguration kopieren und bei **Parameters** z.B. `2.2` eintragen.

Hinweis: `app/__init__.py`, `tests/__init__.py` markieren nur einen Ordner als Python-Paket und enthalten
deshalb keinen Code – das ist so richtig.

## Video vorbereiten

Im Repository ist **kein Video** enthalten (Videos sind zu groß und haben eigene Lizenzen).

**Sofort testen:** `python main.py testvideo` erzeugt aus den Beispielfotos, die mit Ultralytics
installiert werden, ein kurzes Video als `videos/restaurant.mp4`. Es zeigt Personen, aber kein Restaurant –
gut, um Erkennung und Dashboard auszuprobieren.

**Echtes Restaurant-Video:** kostenlos z.B. bei
[Mixkit – „Customers in a minimalist style restaurant“](https://mixkit.co/free-stock-video/customers-in-a-minimalist-style-restaurant-4385/)
(von oben gefilmt), oder bei Pexels / Pixabay mit den Suchbegriffen „restaurant interior people“,
„cafe top view“, „cafeteria“. Wichtig: feste Kamera, Tische gut sichtbar.

1. Video herunterladen, in **`restaurant.mp4`** umbenennen und in den Ordner **`videos/`** legen
   (vorher ein evtl. vorhandenes Testvideo löschen).
2. Tische markieren – entweder
   - `python main.py tables` (Klick = Punkt, ENTER = fertig, Ziffer = Sitzplätze, `s` = speichern), oder
   - im Dashboard unter **Einstellungen**.

Alternativ in `config.json` eine Webcam (`"source": "0"`) oder einen RTSP-Stream eintragen.

## Die Schritte

| Schritt | Skript | Neue Idee |
|---|---|---|
| 1.1 | `phase1/1_1_yolo_basics.py` | YOLO11 auf ein Video, Modellgrößen n/s/m/l/x |
| 1.2 | `phase1/1_2_people_detection.py` | nur Klasse „person“, Mindest-Konfidenz |
| 1.3 | `phase1/1_3_people_counting.py` | Personen zählen |
| 1.4 | `phase1/1_4_capacity_readout.py` | Anzahl vs. Sitzplätze, Auslastungsbalken |
| 2.1 | `phase2/2_1_remove_duplicates.py` | doppelte Boxen entfernen |
| 2.2 | `phase2/2_2_table_occupancy.py` | Tische als Polygone, Person → Tisch |
| 2.3 | `phase2/2_3_occupancy_timer.py` | Wartezeit bevor belegt / frei |
| 2.4 | `phase2/2_4_standing_filter.py` | Pose-Modell, Stehende (Kellner) ignorieren |
| 2.5 | `phase2/2_5_people_per_table.py` | Gäste pro Tisch |
| 2.6 | `phase2/2_6_locked_count.py` | stabile Gästezahl |
| 2.7 | `phase2/2_7_table_timer.py` | Besuchs-Timer + `visits.csv` |
| 3.1 | `phase3/3_1_video_in_browser.py` | MJPEG-Stream mit FastAPI |
| 3.2 | `phase3/3_2_live_numbers.py` | Live-Zahlen als JSON |
| 3.3 | `phase3/3_3_database.py` | SQLite speichern & auswerten |
| 3.4 | `python main.py` | **komplettes Dashboard** |

Alle Skripte aus dem Projektordner starten, z.B. `python phase2/2_4_standing_filter.py`. Fenster mit `q` schließen.

## Dashboard starten

```bash
python main.py
```

Weitere Befehle: `python main.py tables` (Tische markieren), `python main.py test` (Tests), `python main.py 2.7` (einzelner Lernschritt).

- Am Rechner: <http://localhost:8000>
- Vom Handy im selben WLAN: die beim Start angezeigte Adresse `http://<IP>:8000`
  (ggf. Port 8000 in der Firewall freigeben)

**API**: `/api/stats` · `/api/visits` · `/api/history` · `/api/config` (GET/POST) · `/api/snapshot` · `/video`

## Mit Docker starten

Statt Python zu installieren, kann das Dashboard auch in einem Docker-Container laufen.
Voraussetzung: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) bzw. Docker Engine (Linux).

```bash
# 1. Video ablegen
#    videos/restaurant.mp4

# 2. Bauen und starten (der erste Build dauert einige Minuten)
docker compose up -d --build

# 3. Öffnen
#    http://localhost:8000   → unter "Einstellungen" die Tische einzeichnen
```

| Befehl | Zweck |
|---|---|
| `docker compose logs -f` | Ausgaben anzeigen |
| `docker compose down` | stoppen |
| `docker compose up -d --build` | nach einem `git pull` neu bauen und starten |

- **Daten:** `videos/` wird schreibgeschützt eingebunden. Einstellungen (`config.json`) und
  Datenbank liegen im Docker-Volume `restaurant-data` und bleiben bei Updates erhalten.
  `docker compose down -v` setzt alles zurück.
- **Nur das Dashboard:** Die Fenster-Schritte (`phase1/`, `phase2/`, `python main.py tables`)
  brauchen einen Bildschirm und laufen deshalb direkt mit Python, nicht im Container.
- **Kamera:** Eine IP-Kamera funktioniert überall (`rtsp://…` als Videoquelle).
  Eine USB-Webcam nur unter Linux, siehe Kommentar in `docker-compose.yml`.
- **CPU:** Das Image nutzt PyTorch ohne Grafikkarte. Für mehr Tempo `process_width`
  verkleinern (z.B. 960).

## Wichtige Einstellungen (`config.json`)

| Schlüssel | Bedeutung |
|---|---|
| `conf` | Mindest-Konfidenz der Erkennung |
| `dedupe_iou`, `dedupe_contain` | Schwellen für doppelte Boxen |
| `occupy_after_sec` | so lange muss jemand sitzen, bis der Tisch „belegt“ ist |
| `free_after_sec` | so lange muss er leer sein, bis er „frei“ ist |
| `lock_window_sec` | Zeitfenster für die geglättete Gästezahl |
| `sit_ratio` | Oberschenkel-/Rumpf-Verhältnis, unter dem jemand als sitzend gilt |
| `process_width` | Verarbeitungsbreite – kleiner = schneller |

## Wie es funktioniert

- **Sitzen vs. Stehen**: Das Pose-Modell liefert 17 Körperpunkte. Ist der vertikale Abstand
  Hüfte→Knie klein im Vergleich zur Rumpflänge (Schulter→Hüfte), liegt der Oberschenkel waagerecht → sitzt.
  Sind die Knie unter dem Tisch verdeckt, entscheidet das Seitenverhältnis der Box.
- **Zuordnung**: Referenzpunkt ist die Hüftmitte (oder 70 % der Boxhöhe). Liegt er im Tisch-Polygon, gehört die Person zum Tisch.
- **Status-Automat** pro Tisch: `frei → wartet → belegt → geht? → frei`.
- **Glättung**: Häufigster Wert der letzten Sekunden; die angezeigte Zahl wechselt erst, wenn ein neuer Wert ein ganzes Fenster lang stabil ist.

## Tests

```bash
python main.py test              # 11 Logik-Tests, ohne YOLO und ohne Video
python tests/e2e_yolo.py         # End-to-End-Test mit echtem YOLO11 (lädt die Modelle)
```

Die Logik-Tests prüfen Geometrie, Duplikat-Filter, Sitzen/Stehen, Tisch-Zuordnung, Glättung,
den kompletten Tisch-Ablauf, die Pipeline, die Konfiguration und die Videoquelle.
Der End-to-End-Test baut aus den Ultralytics-Beispielfotos ein Video und lässt die echte
Pipeline sowie alle Lernschritte darauf laufen.

Bei jedem Push prüft GitHub Actions automatisch: Logik-Tests, Docker-Build, End-to-End-Test
mit YOLO im Container und das Dashboard mit echtem Video (Reiter **Actions** im Repo).
