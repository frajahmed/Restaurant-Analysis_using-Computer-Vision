# System-Design & Sicherheitsarchitektur – Restaurant Analytics

Stand: Dezember 2026 · Ziel: sicher und stabil für **1.000 → 10.000 → 100.000+ Benutzer**

Dieses Dokument hat drei Teile:

1. **Analyse** – wie die App heute gebaut ist und was davon für viele Kunden nicht trägt
2. **Ziel-Architektur** – System-Design und Software-Architektur, die bis 100.000+ Benutzer wachsen kann
3. **Plan** – in welcher Reihenfolge entwickelt wird, mit Abnahmekriterien pro Phase

Zahlen zu Kosten und Kapazität sind grobe Schätzungen zur Orientierung, keine Messungen.
Sie müssen mit Lasttests (Phase 1) bestätigt werden.

---

## 1. Analyse des heutigen Stands

### 1.1 Wie die App heute aufgebaut ist

```
Browser ──HTTP──▶ FastAPI (1 Prozess) ──▶ SQLite-Datei
                     │
                     └─ Thread: Video lesen → YOLO → Tische → Zahlen   (1 Kamera, im Webserver-Prozess)
```

- Ein Prozess macht alles: Webseiten, API, Videoanalyse (YOLO) und Datenbankzugriffe.
- Eine Kamera, ein Restaurant, eine `config.json`, eine SQLite-Datei.
- Keine Benutzerkonten, kein Login.

Für **einen** Pilotkunden im eigenen Netz ist das in Ordnung. Für zahlende Kunden über das Internet nicht.

### 1.2 Die größte Architektur-Frage: Wo läuft die Videoanalyse?

Die Webseite ist für 100.000 Benutzer **nicht** das schwierige Problem. Das schwierige Problem sind die Kameras:
Jede Kamera braucht ununterbrochen KI-Rechenleistung, egal ob jemand das Dashboard ansieht.

Grobe Rechnung für 100.000 Benutzer:

| Annahme | Wert |
|---|---|
| Benutzer pro Restaurant (Inhaber, Manager, Personal) | ≈ 5 |
| Restaurants | ≈ 20.000 |
| Kameras pro Restaurant | ≈ 2 |
| **Kameras gesamt** | **≈ 40.000** |

| Variante | Was passiert | Folge |
|---|---|---|
| **A: Analyse in der Cloud** | Jede Kamera streamt Video ins Rechenzentrum | Hunderte GPUs dauerhaft, enorme Bandbreite, Video von Gästen verlässt das Restaurant (DSGVO-Risiko) – wirtschaftlich und rechtlich kaum tragbar |
| **B: Analyse vor Ort (Edge)** ✅ | Ein kleiner Rechner im Restaurant (z.B. Jetson Orin Nano, Mini-PC) analysiert, schickt **nur Zahlen** | Cloud verarbeitet nur kleine Ereignisse, Video bleibt im Haus, Kosten wachsen kaum mit den Kameras |

**Entscheidung: Variante B (Edge-Analyse).** Das ist die wichtigste Architektur-Entscheidung dieses
Dokuments – sie löst Skalierung, Kosten und Datenschutz gleichzeitig. Der vorhandene Code in `rcv/`
wird dafür fast unverändert zum **Edge-Agent**.

### 1.3 Bewertung nach Themen

Legende: 🔴 fehlt / kritisch · 🟡 teilweise · 🟢 vorhanden

| Thema | Heute | Risiko bei vielen Kunden | Ziel (Details in Kapitel 2) |
|---|---|---|---|
| **Authentication** | 🔴 kein Login | Jeder mit der Adresse sieht und ändert alles | Konten mit Argon2id-Passwörtern, sichere Sessions, MFA für Inhaber, Passwort-Reset per E-Mail |
| **Authorization** | 🔴 keine Rollen, keine Kunden-Trennung | Kunde A sieht Kunde B | Rollen (Inhaber/Admin/Viewer) + Mandanten-Trennung auf **3 Ebenen** (App, Datenbank-RLS, Tests) |
| **SQL Injection** | 🟢 alle Abfragen parametrisiert | gering | so bleiben; SQLAlchemy Core/ORM, keine String-SQL; DB-Benutzer mit minimalen Rechten |
| **Input Validation** | 🟡 nur Konfiguration geprüft | Absturz/DoS durch riesige Eingaben; beliebige Dateipfade als Videoquelle | Pydantic-Schemas mit Grenzen, `extra="forbid"`, Größenlimit für Anfragen |
| **Output Encoding** | 🔴 Dashboard baut HTML mit `innerHTML` aus Daten | XSS: ein Tischname mit `<script>` läuft im Browser anderer Benutzer | nur `textContent`/Framework-Escaping, strenge Content-Security-Policy |
| **HTTPS Everywhere** | 🔴 nur HTTP | Passwörter und Cookies im Klartext im WLAN | TLS am Reverse-Proxy, HSTS, Secure-Cookies; Edge → Cloud nur TLS |
| **Rate Limits** | 🔴 keine | Passwort-Raten, Überlastung, Kosten | gestuft: Proxy/WAF, pro IP, pro Konto, pro Mandant, pro Gerät – in Redis |
| **Race Conditions** | 🟡 Locks in Threads, aber Einstellungen „last write wins“, Neustart während Speichern | Datenverlust bei gleichzeitigen Änderungen, doppelte Datensätze | Transaktionen, eindeutige Schlüssel, Versionsnummer (optimistic locking) bei Einstellungen, Idempotenz bei Ereignissen |
| **N+1 Queries** | 🟢 heute keine (wenige gruppierte Abfragen) | entstehen, sobald Listen von Restaurants mit Kennzahlen kommen | Aggregat-Abfragen/JOINs, vorberechnete Stunden-Tabellen, Query-Zähler im Test |
| **Live-Daten** | 🟡 Browser fragt jede Sekunde `/api/stats` | 100.000 offene Dashboards = bis zu 100.000 Anfragen/s | Server-Sent Events (Push), Redis Pub/Sub, Edge schickt alle paar Sekunden |
| **Background Jobs** | 🔴 Videoanalyse als Thread im Webserver | Ein Fehler/Speicherleck legt die ganze App lahm; nicht skalierbar | Analyse auf Edge; Cloud-Jobs (Rollups, Webhooks, E-Mails, Berichte) in Job-Queue mit Retries |
| **Webhooks** | 🔴 keine | – | ausgehend: signiert (HMAC), Retries, Zustell-ID; eingehend (z.B. Stripe): Signatur prüfen, idempotent |
| **Idempotency Key** | 🔴 keine | Edge sendet bei Netzproblemen doppelt → doppelte Besuche, doppelte Abrechnung | `Idempotency-Key` bei allen schreibenden Edge-Aufrufen und kritischen API-Aktionen, eindeutiger Index |
| **Error Tracking** | 🔴 `print()` | Fehler bei Kunden bleiben unbemerkt | Sentry (oder selbst gehostet GlitchTip, EU), strukturierte Logs mit Request-ID, Alarme |
| **Error Hygiene** | 🔴 Fehlermeldungen mit Dateipfaden gehen an den Browser | verrät Interna, erleichtert Angriffe | Nutzer sieht neutrale Meldung + Fehler-ID; Details nur im Log |
| **Audit Logging** | 🔴 keins | keine Nachvollziehbarkeit bei Vorfällen | unveränderliches Protokoll: Logins, Rechte, Einstellungen, Exporte, Löschungen – für Inhaber einsehbar |
| **Least Privilege** | 🟡 Docker als Nicht-Root | – | read-only Container, keine Capabilities, getrennte DB-Rollen, Geräte-Tokens nur „Ereignisse schreiben für 1 Gerät“ |
| **Secret Rotation** | 🔴 keine Secrets nötig, weil kein Login | sobald es Secrets gibt: hartkodiert = gefährlich | Secrets nur im Secret-Manager/Umgebung, mehrere gültige Schlüssel gleichzeitig, Rotation geplant |
| **Dependency Scans** | 🔴 keine | bekannte Lücken in Paketen | Dependabot/Renovate, `pip-audit`, Trivy (Image), Bandit/Semgrep (Code), gitleaks (Secrets) in der CI |
| **Backup** | 🔴 keins (SQLite-Datei) | Datenverlust bei Plattenschaden/Fehlbedienung | PostgreSQL mit Point-in-Time-Recovery, tägliche verschlüsselte Kopie in anderem Standort, monatlicher Wiederherstellungstest |
| **Rollback** | 🟡 Git + Docker-Image | Fehlerhaftes Update trifft alle Kunden | versionierte Images, Rolling/Blue-Green-Deploy, Migrationen „erweitern → umstellen → aufräumen“, Feature-Flags |
| **Spend Alerts** | 🔴 keine | Kostenexplosion (z.B. Log-Volumen, Angriff) | Budget-Alarme beim Hoster, Kosten pro Mandant messen, Obergrenzen für Logs/Exporte |

Weitere Punkte, die für das Ziel nötig sind: **Datenschutz/DSGVO** (Hosting in der EU, AVV, Löschkonzept,
keine Videospeicherung), **Monitoring** (Metriken, Health-Checks, Statusseite), **Lasttests**, **Lizenz**
(Ultralytics YOLO ist AGPL-3.0 → kommerzielle Lizenz oder Modell mit freier Lizenz).

---

## 2. Ziel-Architektur

### 2.1 Überblick

```mermaid
flowchart LR
  subgraph R["Restaurant (beim Kunden)"]
    CAM[IP-Kameras] -->|RTSP, nur lokal| EDGE[Edge-Agent<br/>rcv + YOLO]
    EDGE --> Q[(lokaler Puffer<br/>SQLite)]
  end

  subgraph C["Cloud (EU)"]
    WAF[CDN / WAF<br/>DDoS, Rate-Limit] --> LB[Reverse Proxy<br/>TLS, HSTS]
    LB --> API[API-Server<br/>FastAPI, zustandslos<br/>2..N Instanzen]
    API --> PG[(PostgreSQL<br/>RLS pro Mandant)]
    API --> RD[(Redis<br/>Sessions, Limits, Pub/Sub)]
    API --> JOBS[[Job-Queue]]
    JOBS --> W[Worker<br/>Rollups, Webhooks,<br/>E-Mails, Berichte]
    W --> PG
    PG --> BK[(Backups<br/>anderer Standort)]
  end

  Q -->|HTTPS + Geräte-Token<br/>Ereignisse, Idempotency-Key| WAF
  U[Browser / Handy] -->|HTTPS| WAF
  API -.->|Server-Sent Events| U
  W -->|signierte Webhooks| EXT[Kassensystem, Slack, …]
```

**Grundsätze**

1. **Video verlässt das Restaurant nicht.** Die Cloud bekommt nur Zahlen: Besuche, Belegung, Gerätestatus.
2. **API-Server sind zustandslos.** Sessions, Rate-Limits und Live-Daten liegen in Redis, Daten in PostgreSQL – dadurch kann man beliebig viele API-Instanzen starten.
3. **Mandantentrennung ist kein „Filter im Code“, sondern dreifach abgesichert** (2.4).
4. **Alles, was länger dauert oder fehlschlagen kann, ist ein Job** mit Retries und Idempotenz.
5. **Sicher als Standard:** Neue Endpunkte sind ohne Login gesperrt, ohne Rolle verboten, ohne Schema ungültig.

### 2.2 Software-Architektur: modularer Monolith

Keine Microservices am Anfang – sie erhöhen Betriebsaufwand und Fehlerquellen, ohne bei dieser Größe
zu helfen. Stattdessen **ein** Cloud-Dienst mit klar getrennten Modulen, die später einzeln ausgelagert
werden können:

```
cloud/
├── identity/       Konten, Login, Sessions, MFA, Rollen, Mandanten, Einladungen
├── devices/        Edge-Geräte registrieren, Geräte-Tokens, Heartbeat, Ereignis-Annahme (Ingest)
├── analytics/      Besuche, Belegung, Stunden-/Tages-Rollups, Berichte
├── live/           Server-Sent Events für Dashboards (Redis Pub/Sub)
├── settings/       Tische, Kameras, Schwellwerte pro Mandant (versioniert)
├── notifications/  Webhooks, E-Mails, Alarme
├── billing/        Abos, Nutzung, Stripe-Webhooks
├── audit/          Audit-Protokoll
└── platform/       DB, Redis, Jobs, Fehlerbehandlung, Logging, Rate-Limits, Security-Header
edge/               Edge-Agent: rcv-Pipeline + lokaler Puffer + Upload-Client
rcv/                Bildanalyse-Bibliothek (wie heute)
frontend/           Dashboard (später TypeScript-SPA, Auto-Escaping)
```

Regeln: Module sprechen nur über ihre öffentlichen Service-Klassen miteinander, nie direkt auf fremde
Tabellen. Jede Service-Methode bekommt den `TenantContext` aus der Session übergeben.

### 2.3 Technologie

| Bereich | Wahl | Warum |
|---|---|---|
| API | **FastAPI** (wie heute) + Pydantic v2 | bekannt, schnell, Validierung eingebaut |
| Datenbank | **PostgreSQL 16** (verwaltet, EU) | Row-Level-Security, Transaktionen, Replikas, PITR-Backups; SQLite kann nicht mehrere Server bedienen |
| Zeitreihen | Partitionierung nach Monat, ab Phase 3 ggf. TimescaleDB | Belegungsdaten wachsen stetig |
| DB-Zugriff | SQLAlchemy 2 + **Alembic**-Migrationen | parametrisiert, versionierte Schemaänderungen |
| Cache, Limits, Live | **Redis** (verwaltet) | geteilter Zustand für viele API-Instanzen |
| Jobs | **Arq** oder Celery mit Redis | Retries, Zeitplanung, Dead-Letter |
| Proxy/TLS | Caddy oder verwalteter Load Balancer | automatische Zertifikate, HSTS |
| Schutz davor | Cloudflare oder Bunny (CDN/WAF/DDoS) | Angriffe stoppen, bevor sie den Server erreichen |
| Fehler | **Sentry** (oder GlitchTip selbst gehostet) | Fehler mit Kontext, Alarme |
| Metriken/Logs | Prometheus + Grafana + Loki, oder Better Stack | Auslastung, Fehlerraten, Latenzen |
| Secrets | Doppler, Infisical oder Secret-Manager des Hosters | nie im Code oder Image |
| Hosting | EU (z.B. Hetzner, OVH, AWS Frankfurt) | DSGVO, kurze Wege |
| Edge | Python-Agent als Docker-Container / systemd-Dienst | gleicher Code wie heute (`rcv/`) |

### 2.4 Mandantentrennung („kein Kunde sieht einen anderen“)

Drei unabhängige Schutzschichten – eine allein darf versagen, ohne dass Daten fremder Kunden sichtbar werden:

1. **Anwendung:** Der Mandant kommt **nur** aus der serverseitigen Session bzw. dem Geräte-Token,
   **nie** aus URL, Body oder Header. Datenzugriff nur über `TenantScope`-Repositories, die jede Abfrage
   mit `tenant_id` bauen. Fremde IDs ergeben `404` (nicht `403`, damit nichts über fremde Daten verraten wird).
2. **Datenbank – Row-Level-Security:** Jede Tabelle mit Kundendaten hat `tenant_id` und eine Policy
   `USING (tenant_id = current_setting('app.tenant_id')::bigint)`. Die API setzt `app.tenant_id` pro
   Transaktion. Der DB-Benutzer der API ist **nicht** Eigentümer der Tabellen und kann RLS nicht umgehen.
3. **Tests:** Automatische Tests legen zwei Mandanten an und versuchen bei **jedem** Endpunkt, mit
   Mandant A Daten von B zu lesen, zu ändern und zu löschen. Ein neuer Endpunkt ohne diesen Test
   lässt die CI scheitern.

Dazu: Geräte-Tokens gelten für genau ein Gerät eines Mandanten; Exporte, Webhooks und Jobs tragen
die `tenant_id` mit und setzen sie in der DB-Transaktion erneut.

### 2.5 Sicherheit im Detail

**Authentifizierung**
- Passwörter: Argon2id (`argon2-cffi`), mind. 10 Zeichen, Abgleich mit Liste geleakter Passwörter.
- Sessions: zufälliges Token (256 Bit) im Cookie `HttpOnly; Secure; SameSite=Lax`; in Redis/DB nur
  der SHA-256-Hash; Ablauf nach Inaktivität (8 h) und absolut (7 Tage); neues Token nach Login.
- MFA (TOTP) Pflicht für Inhaber und Admins; Wiederherstellungscodes.
- Passwort-Reset & E-Mail-Bestätigung über einmalige, kurzlebige Tokens; gleiche Antwort für
  bekannte und unbekannte Adressen (keine Konto-Aufzählung).
- Login-Schutz: pro IP und pro Konto begrenzt, schrittweise Sperre, Benachrichtigung bei Sperre.
- Später für Ketten: SSO über OIDC/SAML.

**Autorisierung**
- Rollen: `owner` (alles, inkl. Benutzer & Abo), `admin` (Einstellungen, Verlauf), `viewer` (nur lesen).
- Jede Route deklariert ihre Mindestrolle; Standard ist „verboten“.

**Web-Sicherheit**
- CSRF: `SameSite`-Cookie + CSRF-Token-Header bei allen ändernden Anfragen + Origin-Prüfung.
- Header: Content-Security-Policy ohne `unsafe-inline`, `X-Content-Type-Options`, `Referrer-Policy`,
  `frame-ancestors 'none'`, HSTS.
- Ausgabe: kein `innerHTML` mit Daten; alle Texte über `textContent` bzw. Framework-Escaping.
- API-Doku (`/docs`) in Produktion aus.

**Eingaben**
- Pydantic-Schemas mit Längen-, Bereichs- und Mustergrenzen, unbekannte Felder werden abgelehnt.
- Max. 1 MB pro Anfrage (Ingest-Batches ggf. separat begrenzt).
- Videoquellen nur noch auf dem Edge-Gerät konfiguriert; die Cloud öffnet keine Kamera-URLs
  (keine SSRF-Fläche).

**Rate Limits (gestuft, Redis)**

| Ebene | Beispiel-Grenze |
|---|---|
| WAF/Proxy pro IP | 600 Anfragen/min |
| Login pro IP | 20 / 15 min |
| Login pro IP + Konto | 5 / 15 min, Konto-Sperre nach 10 Fehlversuchen |
| API pro Benutzer | 300 Anfragen/min |
| Ingest pro Gerät | 120 Batches/min, max. 500 Ereignisse pro Batch |
| Export/Bericht pro Mandant | 10 / Stunde |

Antwort `429` mit `Retry-After`.

**Secrets & Least Privilege**
- Secrets nur aus Secret-Manager/Umgebung; jeder Schlüssel hat eine ID, mehrere sind gleichzeitig
  gültig → Rotation ohne Ausfall; Rotation alle 90 Tage und sofort bei Verdacht.
- Datenbank-Rollen: `app_runtime` (nur DML, RLS aktiv), `app_migrator` (DDL, nur in der Deploy-Pipeline),
  `app_readonly` (Analysen/Support).
- Container: Nicht-Root, read-only Dateisystem, `cap_drop: ALL`, `no-new-privileges`, Ressourcenlimits.
- Admin-Zugänge zur Infrastruktur nur mit MFA, über VPN/Bastion.

**Audit Logging**
- Append-only-Tabelle (kein UPDATE/DELETE für die App-Rolle), zusätzlich Export in getrennten Log-Speicher.
- Erfasst: Login (ok/fehlgeschlagen), Logout, Passwort/MFA-Änderung, Rollen, Benutzer, Einstellungen,
  Geräte, Exporte, Löschungen, Abo-Änderungen – mit Zeit, Benutzer, Mandant, IP, Request-ID.
- Inhaber sehen das Protokoll ihres Mandanten.

**Error Tracking & Error Hygiene**
- Jede Anfrage bekommt eine Request-ID (Header `X-Request-ID`, in jedem Logeintrag).
- Unerwartete Fehler: Antwort `{"error": "internal_error", "request_id": "…"}` – nie Stacktrace, Pfad oder SQL.
- Sentry mit Datenschutz-Filter (keine Passwörter, Cookies, Tokens).
- Alarme: Fehlerrate, Latenz, Login-Fehler-Spitzen, ausgefallene Edge-Geräte, Queue-Stau.

**Abhängigkeiten & Code**
- CI: `pip-audit`, Trivy (Image + Dateisystem), Bandit/Semgrep, gitleaks; Build schlägt bei
  „hoch/kritisch“ fehl. Dependabot/Renovate für Updates. Versionen gepinnt (Lock-Datei).
- Jährlicher externer Penetrationstest ab Phase 2.

### 2.6 Edge-Agent und Datenfluss

1. Agent analysiert lokal (heutiger `rcv`-Code) und schreibt Ereignisse in eine lokale Warteschlange (SQLite).
2. Upload-Schleife sendet Batches per HTTPS an `POST /v1/ingest` mit
   - `Authorization: Device <token>` (Token pro Gerät, rotierbar, widerrufbar),
   - `Idempotency-Key` pro Batch und eindeutiger `event_id` pro Ereignis.
3. Cloud speichert mit `INSERT … ON CONFLICT (tenant_id, event_id) DO NOTHING` → doppelt gesendet
   ist harmlos (keine Race Condition, kein Duplikat).
4. Offline? Der Agent puffert (Tage) und sendet nach, mit exponentiellem Backoff.
5. Neue Zahlen → Redis Pub/Sub → offene Dashboards bekommen sie per Server-Sent Events.
6. Einstellungen (Tische, Schwellwerte) holt der Agent versioniert aus der Cloud (`ETag`).
7. Updates des Agents: signierte Images, gestaffelt ausgerollt, automatischer Rollback bei
   fehlendem Heartbeat.

Live-Video ins Dashboard nur **lokal im Restaurant-Netz**, nicht über die Cloud.

### 2.7 Datenmodell (Kern)

```
tenants(id, name, plan, created_at)
users(id, email UNIQUE, password_hash, mfa_secret_enc, created_at)
memberships(user_id, tenant_id, role)          -- ein Benutzer kann mehreren Restaurants angehören
sessions(token_hash PK, user_id, tenant_id, csrf_token, created_at, last_seen, ip, user_agent)
devices(id, tenant_id, name, token_hash, last_seen, agent_version)
settings(tenant_id, version, json, updated_by, updated_at)      -- optimistic locking über version
events(tenant_id, event_id, device_id, kind, ts, payload)       -- UNIQUE(tenant_id, event_id), Partitionen pro Monat
visits(tenant_id, id, table_id, start_ts, end_ts, guests)
occupancy_hourly(tenant_id, hour, avg_guests, max_guests, visits) -- Rollup, vom Worker gepflegt
webhook_endpoints(tenant_id, id, url, secret_enc, events)
webhook_deliveries(id, endpoint_id, event_id, status, attempts, next_try_at)
idempotency_keys(tenant_id, key, request_hash, response, created_at) -- 24 h aufbewahrt
audit_log(id, ts, tenant_id, user_id, action, target, ip, request_id, detail)
```

Alle Tabellen mit Kundendaten: `tenant_id NOT NULL` + RLS-Policy + Index beginnend mit `tenant_id`.

### 2.8 Race Conditions, N+1, Live-Daten, Jobs

- **Race Conditions:** Schreibvorgänge in Transaktionen; eindeutige Indizes statt „erst prüfen, dann
  schreiben“; Einstellungen mit Versionsnummer (`If-Match`) → zwei Admins können sich nicht unbemerkt
  überschreiben; Jobs mit Sperre pro Mandant, wo Reihenfolge zählt.
- **N+1:** Übersichten (z.B. alle Filialen einer Kette mit Kennzahlen) als **eine** Aggregat-Abfrage
  auf `occupancy_hourly`; in Tests wird die Zahl der SQL-Abfragen pro Endpunkt begrenzt.
- **Live-Daten:** SSE statt Polling; Edge sendet Live-Zustand alle 2–5 s; Dashboard ohne offene
  Verbindung kostet nichts.
- **Background Jobs:** Rollups (minütlich/stündlich), Webhook-Zustellung, E-Mails, Berichte,
  Aufräumen (Sessions, alte Idempotenz-Schlüssel), Datenaufbewahrung. Jeder Job idempotent,
  mit Retries, Timeout und Dead-Letter-Queue.

### 2.9 Webhooks

- Ausgehend: Kunde registriert URL; jede Zustellung hat `X-Webhook-Id`, Zeitstempel und
  `X-Signature: sha256=HMAC(secret, timestamp.body)`; Retries mit Backoff bis 24 h; Ziel-URLs
  werden gegen private/interne Adressen geprüft (SSRF).
- Eingehend (z.B. Stripe): Signatur prüfen, Ereignis-ID speichern, doppelte ignorieren.

### 2.10 Betrieb: Backup, Rollback, Kosten

| Thema | Umsetzung | Ziel |
|---|---|---|
| Backup | PostgreSQL PITR (WAL-Archiv) + tägliche verschlüsselte Kopie in zweitem Standort; Aufbewahrung 30 Tage | RPO ≤ 5 min, RTO ≤ 4 h |
| Wiederherstellungstest | monatlich automatisch in Testumgebung | nachgewiesen, nicht nur vorhanden |
| Rollback App | unveränderliche, versionierte Images; Rolling/Blue-Green; „zurück“ = vorheriges Image | < 5 min |
| Rollback DB | Migrationen nur rückwärtskompatibel (erweitern → umstellen → aufräumen) | App-Rollback ohne DB-Rollback |
| Feature-Flags | riskante Funktionen pro Mandant schaltbar | schrittweise Einführung |
| Spend Alerts | Budget-Alarm beim Hoster (50/80/100 %), Log-Volumen begrenzt, Kosten pro Mandant gemessen | keine Überraschungsrechnung |
| Umgebungen | lokal → Staging (Kopie ohne Kundendaten) → Produktion | nichts geht ungetestet live |

---

## 3. Kapazität pro Wachstumsstufe

| Stufe | Restaurants (≈) | Cloud-Setup | Grobe Cloud-Kosten/Monat* |
|---|---|---|---|
| **1.000 Benutzer** | ~200 | 2 App-Server, verwaltetes PostgreSQL (1 Replika), Redis, 1 Worker, CDN/WAF | niedrige dreistellige € |
| **10.000 Benutzer** | ~2.000 | 3–6 App-Server (Autoscaling), PostgreSQL mit Read-Replikas + PgBouncer, 2–4 Worker | mittlere dreistellige bis niedrige vierstellige € |
| **100.000+ Benutzer** | ~20.000 | Container-Plattform (Kubernetes o.ä.), partitionierte/Timescale-Daten, mehrere Zonen, Notfall-Standort | vierstellige € |

\* Ohne Edge-Hardware (beim Kunden, einmalig ca. 300–450 € pro Restaurant) und ohne Personal.
Bei Cloud-Videoanalyse (Variante A) lägen die Kosten um ein Vielfaches höher.

---

## 4. Entwicklungsplan

Jede Phase endet erst, wenn ihre **Abnahmekriterien** automatisch geprüft sind.

### Phase 0 – Fundament (vor dem ersten zahlenden Kunden) · ca. 4–6 Wochen
- PostgreSQL + Alembic + RLS; Mandanten, Benutzer, Mitgliedschaften, Rollen
- Login, Sessions in Redis, CSRF, Passwort-Regeln, Login-Rate-Limits, Konto-Sperre
- Sicherheits-Header, CSP, Frontend ohne `innerHTML`-Daten, `/docs` aus
- Pydantic-Validierung überall, Größenlimits, einheitliche Fehlerantworten mit Request-ID
- Audit-Log, strukturierte Logs, Sentry
- HTTPS (Caddy), Docker-Härtung, Secrets aus Umgebung/Secret-Manager
- CI: Mandanten-Isolationstests, pip-audit, Trivy, Bandit, gitleaks
- Backups mit Wiederherstellungstest

**Abnahme:** Cross-Tenant-Tests für jeden Endpunkt grün · keine kritischen Scan-Funde · Restore getestet ·
Login gegen Brute Force getestet · OWASP-ASVS-Level-1-Checkliste erfüllt.

### Phase 1 – Edge-Architektur & 1.000 Benutzer · ca. 4–6 Wochen
- Edge-Agent (rcv + Puffer + Upload), Geräte-Registrierung und -Tokens
- Ingest-API mit Idempotenz, Events-Tabelle, Rollups im Worker
- Live-Dashboard über SSE + Redis Pub/Sub
- Einstellungen versioniert (optimistic locking), Abruf durch Edge
- Lasttest (k6/Locust): 1.000 Benutzer, 200 Geräte; Monitoring & Alarme; Staging-Umgebung

**Abnahme:** doppelt gesendete Batches erzeugen keine Duplikate · Edge 24 h offline → Daten vollständig nachgeliefert ·
p95-Antwortzeit < 300 ms bei Ziel-Last.

### Phase 2 – 10.000 Benutzer · ca. 6–8 Wochen
- MFA, Passwort-Reset, Einladungen per E-Mail
- Webhooks (signiert, Retries), Stripe-Abrechnung (Webhook-Idempotenz)
- Mehrere App-Instanzen + Autoscaling, Read-Replikas, PgBouncer
- Blue-Green-Deploy, Feature-Flags, Statusseite, Spend Alerts
- Externer Penetrationstest

**Abnahme:** Lasttest 10.000 Benutzer / 2.000 Geräte · Rollback in < 5 min geübt · Pentest-Funde behoben.

### Phase 3 – 100.000+ Benutzer · fortlaufend
- Partitionierung/TimescaleDB, Datenaufbewahrung automatisiert
- Mehrere Verfügbarkeitszonen, Notfall-Standort, Disaster-Recovery-Übung
- SSO (OIDC/SAML) für Ketten, Ketten-Übersicht über viele Filialen
- ISO-27001-/SOC-2-Vorbereitung

**Abnahme:** Lasttest 100.000 Benutzer / 20.000 Geräte · DR-Übung bestanden.

---

## 5. Sofort umsetzbar im heutigen Code (ohne Architekturwechsel)

Bis Phase 0 fertig ist, darf die heutige Version **nur im lokalen Netz eines Pilotkunden** laufen,
nicht öffentlich im Internet. Kleine Schritte, die sofort helfen:

1. Server standardmäßig nur auf `127.0.0.1` lauschen lassen (Zugriff aus dem WLAN bewusst einschalten).
2. `innerHTML` im Dashboard durch `textContent` ersetzen (XSS).
3. Fehlermeldungen an den Browser neutral halten.
4. Videoquelle auf den Ordner `videos/` beschränken.
5. Lernschritte 3.1/3.2 nur auf `127.0.0.1`.

---

## 6. Offene Entscheidungen

| Frage | Optionen | Empfehlung |
|---|---|---|
| Hosting | Hetzner/OVH (günstig, mehr Eigenbetrieb) · AWS/GCP Frankfurt (mehr verwaltete Dienste) | Start: verwaltetes PostgreSQL + Redis bei einem EU-Anbieter |
| Login selbst bauen oder Identity-Anbieter | selbst (FastAPI) · Zitadel/Keycloak (selbst gehostet, EU) · Auth0/Clerk (US-Anbieter) | Phase 0 selbst nach diesem Dokument; ab SSO-Bedarf Zitadel prüfen |
| Edge-Hardware | Jetson Orin Nano · Mini-PC mit Hailo/Coral · vorhandener PC | Pilot mit Jetson oder Mini-PC, Ziel: ein Standard-Gerät |
| YOLO-Lizenz | Ultralytics Enterprise · Modell mit freier Lizenz | vor dem Verkauf klären |
| Frontend | aktuelles HTML/JS · TypeScript-SPA (React/Vue) | ab Phase 1 SPA |
