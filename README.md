# fbb – Büroflächen-Simulation

Monte-Carlo-Simulation der Arbeitsplatz- und Meetingraum-Nachfrage eines Büros,
inklusive Streamlit-Dashboard.

Die Simulation beantwortet die Frage: **Wie viele Einzelarbeitsplätze und
Meetingräume braucht ein Büro tatsächlich**, wenn Mitarbeitende in Teilzeit
arbeiten, an bestimmten Wochentagen häufiger vor Ort sind, Ferien beziehen und
einen Teil ihrer Zeit in Meetings verbringen? Statt mit Mittelwerten zu rechnen,
zieht das Modell viele synthetische Jahresverläufe und wertet deren
Belegungsspitzen aus.

## Inhalt

| Datei | Zweck |
| --- | --- |
| [fbb_simulation.py](fbb_simulation.py) | Simulationsmodell, Auswertung und Diagramme (keine UI-Abhängigkeiten) |
| [streamlit_app.py](streamlit_app.py) | Streamlit-Dashboard: Eingaben, Kennzahlen, Risikokennwerte |
| [requirements.txt](requirements.txt) | Abhängigkeiten |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt
```

## Verwendung

### Dashboard

```bash
streamlit run streamlit_app.py
```

Alle Eingaben stehen in der Sidebar; **Run Simulation** startet den Lauf. Die
Folge-Eingaben unter *Standardarbeitsplätze* und die *Risikokennwerte* rechnen
anschliessend auf dem gespeicherten Ergebnis weiter – wer dort Zahlen anpasst,
löst **keine** neue Simulation aus. Dasselbe gilt für die *Risikovorgaben* in der
Sidebar (Schwelle je Tag, zulässige Tage je Kennwert, Bemessungsgrundlage).

Die vier Felder unter *Standardarbeitsplätze* sind mit der berechneten
**Empfehlung** vorbelegt (siehe unten) und danach frei überschreibbar; die
Risikokennwerte rechnen live mit. *Empfehlung übernehmen* stellt die Vorgabewerte
wieder her – automatisch passiert das nur, wenn eine neue Simulation läuft oder
sich die Risikovorgaben ändern.

### Als Bibliothek

```python
from datetime import date
from fbb_simulation import run_simulation, compute_tagespeak_stats

peaks_df, all_meetings, slot_totals = run_simulation(
    start_date=date(2025, 1, 1),
    end_date=date(2025, 12, 31),
    profiles={
        "Abteilung_A": {
            "num_employees": 40,       # Kopfzahl
            "num_fixed_employees": 8,  # davon mit fest zugewiesenem Arbeitsplatz
            "employment_rate": 0.8,    # mittlerer Beschäftigungsgrad
            "office": 0.7,             # Anteil der Arbeitszeit im Büro
            "meeting": 0.3,            # Anteil der Präsenzzeit in Meetings
            "week_factor": {"mon": 0.175, "tue": 0.245, "wed": 0.23,
                            "thu": 0.23, "fri": 0.12},
        },
    },
    iterations=20,
    seed=42,
    meeting_room_max_size={"klein": 4, "mittel": 10, "gross": 20},
    meeting_size_dist={2: 0.45, 3: 0.25, 4: 0.15, 6: 0.1, 10: 0.05},
    meeting_duration_dist={0.5: 0.1, 1.0: 0.6, 1.5: 0.1, 2.0: 0.2},
    meeting_start_time_dist={8: 0.2, 9: 0.2, 10: 0.2, 13: 0.2, 14: 0.2},
    return_slot_totals=True,
)

print(compute_tagespeak_stats(peaks_df, num_fixed_employees=8))
```

### Demo-Lauf

```bash
python fbb_simulation.py
```

Simuliert ein Jahr mit drei Beispieleinheiten und zeigt die Standard-Diagramme.

## Wie das Modell rechnet

Zeitraster: Arbeitstage Mo–Fr, 08:00–17:00 in 18 Slots zu 30 Minuten
(9 Vormittag, 9 Nachmittag). Je Replikation und Organisationseinheit:

1. **Beschäftigungsgrade** werden auf einem Raster (`min_bg`…`max_bg` in
   `step_bg`-Schritten) so gezogen, dass der Mittelwert dem Zielwert des Profils
   entspricht.
2. **Arbeitswochen** werden gewichtet ohne Zurücklegen gezogen – `week_weighting`
   bildet Ferien- und Saisoneffekte je Kalenderwoche ab, `weeks_not_working`
   die Abwesenheit je Person.
3. **Halbtags-Kategorien** (`mon_am`, `mon_pm`, …) werden je Person gezogen; die
   Anzahl folgt dem Beschäftigungsgrad, die Auswahl dem `week_factor`.
4. **Balancing**: Überzählige Präsenz-Halbtage werden entfernt, bis Wochen- und
   Kategoriensummen innerhalb der Toleranz `employment_rate_variability` liegen.
5. **Meetings** werden je Tag aus dem Personenstunden-Budget synthetisiert und
   anwesenden, noch nicht verplanten Mitarbeitenden zugewiesen. Meetings ab
   `min_cleardesk_hours` lösen **Cleardesk** aus: der Arbeitsplatz gilt
   währenddessen als frei und fällt aus der Nachfrage heraus.
6. **Auswertung**: Tagespeak der benötigten Einzelarbeitsplätze über alle
   Einheiten sowie – per Line-Sweep über die Meetings – die maximale Zahl
   gleichzeitig belegter Meetingräume je Grössenklasse.

Bei den Tagespeaks werden die untersten `cut_off_quantile` (Standard 20%) je
Woche verworfen, damit schwach besetzte Randtage die Dimensionierung nicht nach
unten ziehen.

Gleicher `seed` und gleiche Parameter ergeben identische Ergebnisse.

## Wichtige Parameter

| Parameter | Bedeutung |
| --- | --- |
| `profiles` | Organisationseinheiten mit Kopfzahl, Beschäftigungsgrad, Büro- und Meetinganteil sowie `week_factor` |
| `iterations` | Anzahl Replikationen – mehr Durchläufe, stabilere Quantile |
| `weeks_not_working` | Abwesende Wochen je Person (Ferien/Absenzen) |
| `min_cleardesk_hours` | Ab dieser Meetingdauer wird der Arbeitsplatz freigegeben |
| `week_weighting` | Gewicht je ISO-Kalenderwoche, siehe `build_week_weighting_from_weeks` und `scale_week_weighting` |
| `meeting_*_dist` | Verteilungen für Teilnehmerzahl, Dauer und Startzeit der Meetings |
| `meeting_room_max_size` | Maximale Teilnehmerzahl je Raumklasse, z.B. `{"klein": 4, "mittel": 10, "gross": 20}` |
| `employment_rate_variability` | Relative Toleranz beim Balancing |
| `return_slot_totals` | Liefert zusätzlich die Slot-Summen – Voraussetzung für die Risikokennwerte |

## Ergebnisse

`run_simulation` liefert:

- **`peaks_df`** – je (`replication`, `weekNumber`, `date`) der Tagespeak der
  benötigten Einzelarbeitsplätze über alle Einheiten (ohne fixe Arbeitsplätze).
- **`all_meetings`** – ein Datensatz je Meeting inkl. Raumklasse
  (`meeting_room_size`).
- **`slot_totals_df`** (nur mit `return_slot_totals=True`) – die
  Einzel-AP-Nachfrage je Zeitslot, getrennt nach Sharing-Pool (`einzel_ap`) und
  fest zugewiesenen Plätzen (`einzel_ap_fixed`).

### Kennzahlen und Diagramme

| Funktion | Ergebnis |
| --- | --- |
| `compute_tagespeak_stats` | Absoluter Jahrespeak, max. und medianer Ø-Tagespeak der Einzelarbeitsplätze |
| `compute_meetingroom_stats` | Dieselben Kennzahlen je Meetingraum-Grössenklasse |
| `plot_tagespeak`, `plot_meetingrooms` | Bedarf je Abdeckungsquantil (5%…100%) als Balkendiagramm |
| `compute_required_rooms` | Benötigte Räume als Maximum gleichzeitiger Meetings je Gruppe |
| `select_bemessungslauf` | Replikation mit dem höchsten Ø-Tagespeak – optionale Bemessungsgrundlage, siehe unten |
| `build_room_occupancy_slots` | 30-Minuten-Belegungsraster je Raum (für Detailanalysen) |

### Risikokennwerte

Sie vergleichen das **geplante Angebot** (im Dashboard unter
*Standardarbeitsplätze* eingebbar) mit der simulierten Nachfrage:

| Funktion | Ergebnis |
| --- | --- |
| `compute_reserve_am_jahrespeak` | Freie Einzel-APs beim absoluten Jahrespeak; positiv = Reserve, negativ = Überlastung |
| `compute_tage_ohne_standard_mit_arbeitsmoeglichkeit` | **Risikokennwert 1** – Tage pro Jahr, an denen >2% der Bedarfsstunden nur auf eine Arbeitsmöglichkeit ausweichen können |
| `compute_tage_ohne_standard_und_arbeitsmoeglichkeit` | **Risikokennwert 2** – Tage pro Jahr, an denen >2% der Bedarfsstunden nur noch einen Sekundärarbeitsplatz haben |

Beide Tages-Kennwerte mitteln standardmässig über alle Replikationen. `quantile=`
liefert stattdessen die Tageszahl, die mindestens dieser Anteil der Läufe
einhält; `replication=` schränkt auf eine einzelne Replikation ein. Im Dashboard
rechnen sie immer auf derselben Grundlage wie die Empfehlung, damit die
angezeigten Tageszahlen zur ausgewiesenen Empfehlung passen.

### Empfehlung

`compute_ap_empfehlung` dreht die Kennwerte um: Statt ein Angebot zu bewerten,
sucht es das **kleinste** Angebot, das beide Vorgaben einhält (Standard:
Risikokennwert 1 höchstens 2 Tage, Risikokennwert 2 keinen Tag). Vorrangig
minimiert wird die Zahl der Standardarbeitsplätze.

```python
from fbb_simulation import compute_ap_empfehlung

compute_ap_empfehlung(slot_totals, zugewiesen_ap=8, quantile=0.9)
# -> {"shared_ap": 34, "zugewiesen_ap": 8, "arbeitsmoeglichkeiten": 2, ...}
```

#### Bemessungsgrundlage

`quantile=0.9` (Standard) verlangt, dass die Vorgaben in mindestens 90% der
Replikationen eingehalten sind. Das ist konservativ, hängt aber nicht davon ab,
welcher einzelne Lauf zufällig auffällt, und wird mit mehr Iterationen stabiler
statt extremer.

Die Alternative `replication=<n>, quantile=None` rechnet auf einem einzelnen Lauf
– etwa dem aus `select_bemessungslauf`, der Replikation mit dem höchsten
durchschnittlichen Tagespeak. **Vorsicht:** Dieser Lauf ist nicht zwingend der
mit dem höchsten Platzbedarf. Der Ø-Tagespeak wird von *einer* Kalenderwoche
entschieden, die Risikokennwerte zählen dagegen Tage über das ganze Jahr – ein
Lauf mit einer Ausreisserwoche, aber sonst ruhigem Jahr, schneidet bei den
Kennwerten gut ab. In einem Beispiellauf brauchte der so gewählte Lauf 37
Standard-APs, der anspruchsvollste Lauf derselben Simulation aber 41.

#### Wie gesucht wird

Zwei Eigenschaften der Kennwerte machen das billig – kein Raster über zwei
Dimensionen, sondern zwei Binärsuchen:

1. Risikokennwert 2 hängt nur von der **Summe** aus Standard-APs und
   Arbeitsmöglichkeiten ab und fällt monoton darin. Die kleinste zulässige Summe
   steht damit direkt fest.
2. Zu jeder Zahl Standard-APs ist die Differenz zu dieser Summe die optimale Zahl
   Arbeitsmöglichkeiten: weniger verletzt Kennwert 2, mehr verschlechtert
   Kennwert 1 – denn zusätzliche Arbeitsmöglichkeiten fangen genau die Stunden
   auf, die sonst auf einen Sekundär-AP ausweichen, und zählen dann in Kennwert 1.
   Entlang dieser Geraden fällt Kennwert 1 monoton in der Zahl der Standard-APs.

Im Quantil-Modus bleibt beides gültig, weil `_quantil_wert` ohne Interpolation
definiert ist: „Quantil ≤ Grenze“ ist dort gleichbedeutend mit „mindestens
`quantile` der Läufe halten die Grenze ein“ – und diese Bedingung erbt die
Monotonie der einzelnen Läufe.

Eine Lösung existiert immer (bei null Arbeitsmöglichkeiten ist Kennwert 1 null).
Das Optimum liegt per Konstruktion an der Kante – `sensitivity` im Ergebnis zeigt
daher beide Kennwerte für ein paar Plätze mehr und weniger.

Die fest **zugewiesenen** Plätze stammen aus den Profilen und sind keine freie
Grösse; minimiert wird nur der Sharing-Pool. `absoluter_jahrespeak=` steuert
zusätzlich die empfohlene Zahl Sekundärarbeitsplätze – mit dem `max_daily_peak`
aus `compute_tagespeak_stats` wird `compute_reserve_am_jahrespeak` gerade null.

## Speicherbedarf

`run_simulation` aggregiert direkt je Zeitslot; die Ergebnisgrösse wächst mit
Iterationen × Tagen × Slots und ist **unabhängig von der Mitarbeiterzahl**.

`run_simulation_alldata` liefert dasselbe Modell mit einem Datensatz je
Mitarbeitendem/Tag/Slot (Iterationen × Mitarbeitende × Tage × Slots) – deutlich
speicherintensiver und nur sinnvoll, wenn das Detail je Person wirklich
gebraucht wird. Beide Varianten nutzen denselben Kern (`_simulate_unit`) und
erzeugen bei gleichem Seed identische Ziehungen.

## Begriffe

| Begriff | Bedeutung |
| --- | --- |
| **BG** | Beschäftigungsgrad (Pensum) einer Person |
| **Einzel-AP** | Einzelarbeitsplatz |
| **Standard-AP** | Shared (Sharing-Pool) + Zugewiesen (fest) |
| **Arbeitsmöglichkeit** | Flexible Ausweichfläche, z.B. Touchdown oder Fokusraum |
| **Sekundär-AP** | Arbeitsplatz in anderen Flächentypen, z.B. Cafeteria oder Lounge |
| **Cleardesk** | Freigabe des Arbeitsplatzes während eines längeren Meetings |
| **Tagespeak** | Maximale gleichzeitige Belegung an einem Tag |
| **Replikation** | Ein Simulationsdurchlauf über den gesamten Zeitraum |
| **Bemessungsgrundlage** | Worauf Empfehlung und Risikokennwerte rechnen: Quantil über alle Läufe (Standard) oder ein einzelner Lauf |
