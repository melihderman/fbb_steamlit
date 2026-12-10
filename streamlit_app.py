"""Streamlit-Dashboard für die Büro-Simulation aus `fbb_simulation`.

Die Sidebar sammelt alle Eingaben (Simulationsparameter, Profile der
Organisationseinheiten, Meeting-Verteilungen, Wochengewichte, Risikovorgaben).
"Run Simulation" startet `run_simulation` und legt das Ergebnis in
`st.session_state` ab.

Der Ergebnisbereich rechnet ausschliesslich auf diesem gespeicherten Ergebnis.
Die Empfehlung (`compute_ap_empfehlung`), die Folge-Eingaben (Anzahl Standard-
arbeitsplätze, Arbeitsmöglichkeiten, Sekundärarbeitsplätze) und die daraus
abgeleiteten Risikokennwerte reagieren daher sofort, ohne die teure Simulation
erneut laufen zu lassen.

Empfehlung und Risikokennwerte rechnen immer auf derselben Bemessungsgrundlage,
damit die angezeigten Kennwerte zur ausgewiesenen Empfehlung passen: entweder auf
einem Quantil über alle Läufe (Standard) oder auf einem einzelnen Lauf aus
`select_bemessungslauf`. Umschaltbar in der Sidebar unter *Risikovorgaben*.

Start:  streamlit run streamlit_app.py
"""

import math
from datetime import date

import pandas as pd
import streamlit as st

from fbb_simulation import (
    build_week_weighting_from_weeks,
    compute_ap_empfehlung,
    compute_meetingroom_stats,
    compute_reserve_am_jahrespeak,
    compute_tage_ohne_standard_mit_arbeitsmoeglichkeit,
    compute_tage_ohne_standard_und_arbeitsmoeglichkeit,
    compute_tagespeak_stats,
    plot_meetingrooms,
    plot_tagespeak,
    run_simulation,
    scale_week_weighting,
    select_bemessungslauf,
)

st.set_page_config(page_title="Office Simulation Dashboard", layout="wide")
st.title("🏢 Office Simulation Dashboard")

# ---------------------------
# Konstanten & Vorgabewerte
# ---------------------------

#: Fester Seed - gleiche Eingaben liefern damit reproduzierbare Ergebnisse.
SEED = 42

#: Relative Toleranz für Beschäftigungsgrad und Präsenz-Balancing.
EMPLOYMENT_RATE_TOLERANCE = 0.05

#: Reihenfolge der Meetingraum-Grössenklassen in der Auswertung.
ROOM_ORDER = ("klein", "mittel", "gross")

#: Anteil der Tagesbedarfsstunden, ab dem ein Tag als eingeschränkt gilt.
DEFAULT_RISK_THRESHOLD = 0.02

#: Allgemeine Empfehlung: zulässige Tage pro Jahr je Risikokennwert.
DEFAULT_MAX_TAGE_OHNE_STANDARD = 2
DEFAULT_MAX_TAGE_OHNE_ALTERNATIVE = 0

#: Bemessungsgrundlage der Empfehlung.
BASIS_QUANTIL = "Quantil über alle Läufe"
BASIS_LAUF = "Einzelner Lauf (max. Ø-Tagespeak)"

#: Anteil der Läufe, der die Vorgaben im Quantil-Modus einhalten muss.
DEFAULT_EMPFEHLUNG_QUANTIL = 90

#: Eingabefeld -> Schlüssel der Empfehlung aus `compute_ap_empfehlung`.
AP_WIDGET_KEYS = {
    "std_shared": "shared_ap",
    "std_zugewiesen": "zugewiesen_ap",
    "std_arbeitsmoeglichkeiten": "arbeitsmoeglichkeiten",
    "std_sekundaer": "sekundaer_ap",
}

DEFAULT_START_DATE = date(2025, 1, 1)
DEFAULT_END_DATE = date(2025, 12, 31)

#: Relative Präsenz je Wochentag (Mo-Fr), Ø Anwesenheit in % der Mitarbeitenden
#: nach Leesman (2025), wie im Webtool; nur das Verhältnis zählt (wird normiert).
DEFAULT_WEEK_FACTOR = {
    "mon": 0.25,
    "tue": 0.39,
    "wed": 0.37,
    "thu": 0.41,
    "fri": 0.21,
}

#: Relatives Gewicht je ISO-Kalenderwoche (Ferien-/Saisoneffekte).
DEFAULT_WEEK_SCALE = {
    1: 33,
    2: 33,
    3: 33,
    4: 33,
    5: 37,
    6: 37,
    7: 37,
    8: 37,
    9: 35,
    10: 35,
    11: 35,
    12: 35,
    13: 35,
    14: 33,
    15: 33,
    16: 33,
    17: 33,
    18: 31,
    19: 31,
    20: 31,
    21: 31,
    22: 37,
    23: 37,
    24: 37,
    25: 37,
    26: 37,
    27: 33,
    28: 33,
    29: 33,
    30: 33,
    31: 27,
    32: 27,
    33: 27,
    34: 27,
    35: 27,
    36: 37,
    37: 37,
    38: 37,
    39: 37,
    40: 37,
    41: 37,
    42: 37,
    43: 37,
    44: 39,
    45: 39,
    46: 39,
    47: 39,
    48: 39,
    49: 27,
    50: 27,
    51: 27,
    52: 27,
}

#: Organisationseinheiten mit Kopfzahl, Beschäftigungsgrad, Büro- und Meetinganteil.
DEFAULT_PROFILES = {
    "Abteilung_A": {
        "num_employees": 40,
        "num_fixed_employees": 5,
        "employment_rate": 0.8,
        "office": 0.7,
        "meeting": 0.3,
        "not_office": 0.3,
        "week_factor": DEFAULT_WEEK_FACTOR,
    },
    "Team_B": {
        "num_employees": 30,
        "num_fixed_employees": 3,
        "employment_rate": 0.75,
        "office": 0.6,
        "meeting": 0.25,
        "not_office": 0.4,
        "week_factor": DEFAULT_WEEK_FACTOR,
    },
    "Funktion_C": {
        "num_employees": 30,
        "num_fixed_employees": 2,
        "employment_rate": 0.85,
        "office": 0.8,
        "meeting": 0.4,
        "not_office": 0.2,
        "week_factor": DEFAULT_WEEK_FACTOR,
    },
}

#: Verteilung der Teilnehmerzahl je Meeting.
DEFAULT_MEETING_SIZE_DIST = {
    2: 0.45,
    3: 0.25,
    4: 0.15,
    5: 0.04,
    6: 0.03,
    7: 0.02,
    8: 0.01,
    9: 0.01,
    10: 0.01,
    11: 0.01,
    12: 0.01,
    13: 0.01,
}

#: Verteilung der Meetingdauer in Stunden.
DEFAULT_MEETING_DURATION_DIST = {
    0.5: 0.1,
    1.0: 0.6,
    1.5: 0.1,
    2.0: 0.15,
    2.5: 0.01,
    3.0: 0.01,
    3.5: 0.01,
    4.0: 0.02,
}

#: Verteilung der Meeting-Startzeiten (Tageszeit als Dezimalstunde).
DEFAULT_MEETING_START_TIME_DIST = {
    8: 0.07,
    8.5: 0.05,
    9: 0.09,
    9.5: 0.05,
    10: 0.11,
    10.5: 0.06,
    11: 0.07,
    11.5: 0.03,
    12: 0.02,
    12.5: 0.01,
    13: 0.08,
    13.5: 0.07,
    14: 0.08,
    14.5: 0.04,
    15: 0.06,
    15.5: 0.03,
    16: 0.05,
    16.5: 0.03,
}

#: Maximale Teilnehmerzahl je Meetingraum-Grössenklasse.
DEFAULT_MEETING_ROOM_MAX_SIZE = {"klein": 4, "mittel": 8, "gross": 16}


# ---------------------------
# Hilfsfunktionen
# ---------------------------
def normalize_dict(d: dict) -> dict:
    """Skaliert die Werte eines dict so, dass sie sich zu 1 aufsummieren.

    Ein dict ohne positive Summe wird unverändert zurückgegeben.
    """
    s = sum(d.values())
    return {k: v / s for k, v in d.items()} if s > 0 else d


def dist_editor(subheader: str, defaults: dict, value_col: str) -> dict:
    """Editierbare Verteilungstabelle in der Sidebar; liefert sie normiert zurück.

    Parameters
    ----------
    subheader : str
        Überschrift des Sidebar-Abschnitts.
    defaults : dict
        Vorbelegung als ``{Wert: Wahrscheinlichkeit}``.
    value_col : str
        Spaltenname der Wertespalte (z.B. 'size', 'duration').
    """
    st.sidebar.subheader(subheader)
    df = pd.DataFrame(list(defaults.items()), columns=[value_col, "probability"])
    df = st.sidebar.data_editor(df, num_rows="dynamic")
    return normalize_dict(dict(zip(df[value_col], df["probability"])))


def build_profiles(edited_df: pd.DataFrame) -> dict:
    """Wandelt die editierte Profiltabelle zurück in das Profil-dict der Simulation.

    Die Wochentagsspalten (`wf_*`) werden je Einheit wieder zu einem normierten
    `week_factor` zusammengefasst.
    """
    wf_columns = [c for c in edited_df.columns if c.startswith("wf_")]
    profiles = {}
    for _, row in edited_df.iterrows():
        week_factor = {c.replace("wf_", ""): row[c] for c in wf_columns}
        raw_num_fixed = row.get("num_fixed_employees", 0)
        profiles[row["unit"]] = {
            "num_employees": int(row["num_employees"]),
            "num_fixed_employees": (
                int(raw_num_fixed) if pd.notna(raw_num_fixed) else 0
            ),
            "employment_rate": float(row["employment_rate"]),
            "office": float(row["office"]),
            "meeting": float(row["meeting"]),
            "not_office": float(row["not_office"]),
            "week_factor": normalize_dict(week_factor),
        }
    return profiles


def build_room_bounds(
    meeting_room_max_size: dict, meeting_size_dist: dict
) -> dict[str, tuple[int, int]]:
    """Leitet je Raumklasse das Teilnehmer-Intervall (von, bis) aus den Kapazitäten ab.

    Die Untergrenze der kleinsten Klasse ist die kleinste vorkommende
    Meetinggrösse, jede weitere Klasse beginnt bei der Kapazität der vorhergehenden
    plus eins.
    """
    lower = (int(min(meeting_size_dist)) if meeting_size_dist else 2) - 1
    bounds = {}
    for room in ROOM_ORDER:
        cap = int(meeting_room_max_size.get(room, lower))
        bounds[room] = (lower + 1, cap)
        lower = cap
    return bounds


# ---------------------------
# Sidebar: Simulationsparameter
# ---------------------------
st.sidebar.header("Simulation Settings")
iterations = st.sidebar.slider("Iterations", 1, 200, 20)
min_bg = st.sidebar.slider("Min BG", 0.0, 1.0, 0.4, 0.1)
max_bg = st.sidebar.slider("Max BG", 0.0, 1.0, 1.0, 0.1)
step_bg = st.sidebar.slider("Step BG", 0.01, 0.2, 0.1, 0.01)
weeks_not_working = st.sidebar.slider("Weeks Not Working", 0, 12, 7)
min_cleardesk_hours = st.sidebar.slider("Cleardesk Hours", 0.5, 4.0, 2.0, 0.5)
cut_off_quantile = st.sidebar.slider("Cut-off Quantile", 0.0, 0.5, 0.2, 0.05)

# ---------------------------
# Sidebar: Risikovorgaben
# ---------------------------
# Diese drei Werte definieren, was "nennenswerte Einschränkung" heisst und wie
# viel davon zulässig ist. Sie steuern Empfehlung und Risikokennwerte gleicher-
# massen - beides rechnet auf dem gespeicherten Ergebnis weiter.
st.sidebar.header("Risikovorgaben")
st.sidebar.caption("Wirkt sofort - löst keine neue Simulation aus.")
risk_threshold = (
    st.sidebar.slider(
        "Nennenswerte Einschränkung ab (% der Tagesbedarfsstunden)",
        0.0,
        20.0,
        DEFAULT_RISK_THRESHOLD * 100,
        0.5,
    )
    / 100
)
max_tage_ohne_standard = st.sidebar.number_input(
    "Max. Tage ohne Standard-AP (Risikokennwert 1)",
    min_value=0,
    max_value=260,
    value=DEFAULT_MAX_TAGE_OHNE_STANDARD,
    step=1,
)
max_tage_ohne_alternative = st.sidebar.number_input(
    "Max. Tage ohne Arbeitsmöglichkeit (Risikokennwert 2)",
    min_value=0,
    max_value=260,
    value=DEFAULT_MAX_TAGE_OHNE_ALTERNATIVE,
    step=1,
)
empfehlung_basis = st.sidebar.radio(
    "Basis der Empfehlung",
    (BASIS_QUANTIL, BASIS_LAUF),
    help=(
        "Quantil: die Vorgaben müssen in mindestens diesem Anteil der Läufe "
        "eingehalten sein - unabhängig davon, welcher einzelne Lauf zufällig "
        "auffällt, und mit mehr Iterationen stabiler. Einzelner Lauf: nur die "
        "Replikation mit dem höchsten Ø-Tagespeak. Achtung, das ist nicht "
        "zwingend der Lauf mit dem höchsten Platzbedarf - eine einzelne "
        "Spitzenwoche macht noch kein anspruchsvolles Jahr."
    ),
)
empfehlung_quantil = (
    st.sidebar.slider(
        "… davon eingehalten von (% der Läufe)",
        50,
        100,
        DEFAULT_EMPFEHLUNG_QUANTIL,
        5,
        disabled=empfehlung_basis != BASIS_QUANTIL,
    )
    / 100
)

# ---------------------------
# Sidebar: Profile
# ---------------------------
st.sidebar.subheader("Profiles")
profiles_df = (
    pd.DataFrame.from_dict(DEFAULT_PROFILES, orient="index")
    .reset_index()
    .rename(columns={"index": "unit"})
)
# week_factor in eigene wf_*-Spalten ausklappen, damit er editierbar wird
week_df = profiles_df["week_factor"].apply(pd.Series)
week_df.columns = [f"wf_{c}" for c in week_df.columns]
profiles_df = pd.concat([profiles_df.drop(columns=["week_factor"]), week_df], axis=1)
profiles = build_profiles(st.sidebar.data_editor(profiles_df, num_rows="dynamic"))

# ---------------------------
# Sidebar: Meeting-Verteilungen
# ---------------------------
meeting_size_dist = dist_editor(
    "Meeting Size Distribution", DEFAULT_MEETING_SIZE_DIST, "size"
)
meeting_duration_dist = dist_editor(
    "Meeting Duration Distribution", DEFAULT_MEETING_DURATION_DIST, "duration"
)
meeting_start_time_dist = dist_editor(
    "Meeting Start Time Distribution", DEFAULT_MEETING_START_TIME_DIST, "start_time"
)

st.sidebar.subheader("Meeting Room Max Size")
room_size_df = st.sidebar.data_editor(
    pd.DataFrame(
        list(DEFAULT_MEETING_ROOM_MAX_SIZE.items()), columns=["room", "capacity"]
    ),
    num_rows="dynamic",
)
meeting_room_max_size = dict(zip(room_size_df["room"], room_size_df["capacity"]))

st.sidebar.subheader("Week Scale")
week_scale_df = st.sidebar.data_editor(
    pd.DataFrame(list(DEFAULT_WEEK_SCALE.items()), columns=["week", "scale"]),
    num_rows="dynamic",
)
week_scale = dict(zip(week_scale_df["week"], week_scale_df["scale"]))


# ---------------------------
# Cache: Simulation
# ---------------------------
@st.cache_data(show_spinner=False)
def _cached_simulation(
    start_date,
    end_date,
    profiles,
    min_bg,
    max_bg,
    step_bg,
    tolerance,
    weeks_not_working,
    iterations,
    seed,
    min_cleardesk_hours,
    meeting_room_max_size,
    week_weighting,
    meeting_size_dist,
    meeting_duration_dist,
    meeting_start_time_dist,
):
    """Cache-Wrapper um `run_simulation`: identische Eingaben -> Wiederverwendung."""
    return run_simulation(
        start_date=start_date,
        end_date=end_date,
        profiles=profiles,
        min_bg=min_bg,
        max_bg=max_bg,
        step_bg=step_bg,
        employment_rate_variability=tolerance,
        weeks_not_working=weeks_not_working,
        iterations=iterations,
        seed=seed,
        min_cleardesk_hours=min_cleardesk_hours,
        meeting_room_max_size=meeting_room_max_size,
        week_weighting=week_weighting,
        meeting_size_dist=meeting_size_dist,
        meeting_duration_dist=meeting_duration_dist,
        meeting_start_time_dist=meeting_start_time_dist,
        return_slot_totals=True,
    )


# ---------------------------
# Run Simulation
# ---------------------------
if st.sidebar.button("Run Simulation"):
    try:
        with st.status("Simulation läuft …", expanded=True) as status:
            st.write("📦 Baue Wochengewichtung …")
            weeks_in_range = (
                pd.date_range(
                    start=DEFAULT_START_DATE, end=DEFAULT_END_DATE, freq="W-MON"
                )
                .isocalendar()
                .week.unique()
            )
            week_weighting = build_week_weighting_from_weeks(
                weeks=weeks_in_range, weight=1.0
            )
            week_weighting = scale_week_weighting(week_weighting, week_scale)
            week_weighting = normalize_dict(week_weighting)

            st.write("🧮 Starte Simulation …")
            peaks_df, all_meetings, slot_totals = _cached_simulation(
                DEFAULT_START_DATE,
                DEFAULT_END_DATE,
                profiles,
                min_bg,
                max_bg,
                step_bg,
                EMPLOYMENT_RATE_TOLERANCE,
                weeks_not_working,
                iterations,
                SEED,
                min_cleardesk_hours,
                meeting_room_max_size,
                week_weighting,
                meeting_size_dist,
                meeting_duration_dist,
                meeting_start_time_dist,
            )

            status.update(label="Fertig ✅", state="complete")

        # Ergebnisse persistieren: Folge-Eingaben (Standardarbeitsplätze,
        # Risikokennwerte) sollen ohne erneute (teure) Simulation reagieren.
        st.session_state["sim_results"] = {
            "peaks_df": peaks_df,
            "all_meetings": all_meetings,
            "slot_totals": slot_totals,
            "total_fixed_employees": sum(
                int(profile.get("num_fixed_employees", 0))
                for profile in profiles.values()
            ),
        }
        # Zählt jeden Lauf mit; Teil der Empfehlungs-Signatur weiter unten und
        # damit der Auslöser, die AP-Eingabefelder neu vorzubelegen.
        st.session_state["sim_run_id"] = st.session_state.get("sim_run_id", 0) + 1

    except Exception as e:
        # Sichtbarer Fehler statt App-Abbruch
        st.error("Die Simulation ist fehlgeschlagen.")
        st.exception(e)
        st.session_state.pop("sim_results", None)

# ---------------------------
# Ergebnisse (reagieren live auf Sidebar- und Folge-Eingaben,
# ohne die Simulation neu laufen zu lassen)
# ---------------------------
if "sim_results" in st.session_state:
    res = st.session_state["sim_results"]
    peaks_df = res["peaks_df"]
    all_meetings = res["all_meetings"]
    slot_totals = res["slot_totals"]
    total_fixed_employees = res["total_fixed_employees"]

    st.success("Simulation complete!")

    # ---------------------------
    # Kennzahlen
    # ---------------------------
    tagespeak_stats = compute_tagespeak_stats(
        peaks_df,
        cut_off_quantile=cut_off_quantile,
        num_fixed_employees=total_fixed_employees,
    )
    room_bounds = build_room_bounds(meeting_room_max_size, meeting_size_dist)
    room_stats = {
        size: compute_meetingroom_stats(all_meetings, size) for size in ROOM_ORDER
    }

    st.subheader("Einzelarbeitsplätze")
    col1, col2 = st.columns(2)
    col1.metric("Absoluter Jahrespeak", f"{tagespeak_stats['max_daily_peak']:.0f}")
    col2.metric("Max. Ø-Tagespeak", f"{tagespeak_stats['max_avg_peak']:.0f}")
    with st.expander("Verteilung ansehen"):
        st.pyplot(
            plot_tagespeak(peaks_df, cut_off_quantile, total_fixed_employees),
            clear_figure=True,
        )

    st.subheader("Meetingräume")
    for col, size in zip(st.columns(len(ROOM_ORDER)), ROOM_ORDER):
        lo, hi = room_bounds[size]
        col.metric(
            f"{size.capitalize()} ({lo}–{hi} P)",
            # Aufrunden: ein angebrochener Raum ist für die Planung ein ganzer Raum
            f"{math.ceil(room_stats[size]['max_avg_peak'] - 1e-9)}",
        )
    with st.expander("Verteilung ansehen"):
        for size in ROOM_ORDER:
            st.markdown(f"### {size.capitalize()} Meetingräume")
            st.pyplot(plot_meetingrooms(all_meetings, size), clear_figure=True)

    # ---------------------------
    # Empfehlung
    # ---------------------------
    # Die gewählte Basis gilt für Empfehlung UND Risikokennwerte, damit die
    # angezeigten Tageszahlen zur ausgewiesenen Empfehlung passen.
    bemessungslauf = select_bemessungslauf(
        peaks_df,
        cut_off_quantile=cut_off_quantile,
        num_fixed_employees=total_fixed_employees,
    )
    if empfehlung_basis == BASIS_QUANTIL:
        basis_replication, basis_quantil = None, empfehlung_quantil
        basis_text = (
            f"{empfehlung_quantil:.0%} der {iterations} Läufe halten die Vorgaben ein"
        )
    else:
        basis_replication, basis_quantil = bemessungslauf, None
        basis_text = f"einzelner Lauf (Replikation {bemessungslauf})"
    empfehlung = compute_ap_empfehlung(
        slot_totals,
        zugewiesen_ap=total_fixed_employees,
        replication=basis_replication,
        quantile=basis_quantil,
        threshold=risk_threshold,
        max_tage_ohne_standard=max_tage_ohne_standard,
        max_tage_ohne_alternative=max_tage_ohne_alternative,
        absoluter_jahrespeak=tagespeak_stats["max_daily_peak"],
    )

    # ---------------------------
    # Standardarbeitsplätze (editierbare Folge-Eingaben nach der Simulation)
    # ---------------------------
    st.subheader("Standardarbeitsplätze")
    st.caption(
        f"Empfohlen ist die kleinste Platzzahl, bei der Risikokennwert 1 höchstens "
        f"{max_tage_ohne_standard:.0f} und Risikokennwert 2 höchstens "
        f"{max_tage_ohne_alternative:.0f} Tage erreicht - vorrangig minimiert werden "
        f"die Standardarbeitsplätze. Basis: {basis_text}."
    )

    # Die Empfehlung ist Vorgabewert, nicht Zwang: sie wird nur neu gesetzt, wenn
    # sich Simulation oder Risikovorgaben geändert haben (oder der Nutzer den
    # Button drückt). Danach gehören die Felder dem Nutzer - `number_input` liest
    # seinen Wert aus `st.session_state`, sobald der Key existiert.
    empfehlung_signature = (
        st.session_state.get("sim_run_id"),
        cut_off_quantile,
        risk_threshold,
        max_tage_ohne_standard,
        max_tage_ohne_alternative,
        empfehlung_basis,
        empfehlung_quantil,
    )
    if st.button(
        "↺ Empfehlung übernehmen",
        help="Setzt alle vier Felder zurück auf die berechnete Empfehlung.",
    ):
        st.session_state.pop("empfehlung_signature", None)
    if st.session_state.get("empfehlung_signature") != empfehlung_signature:
        st.session_state["empfehlung_signature"] = empfehlung_signature
        for widget_key, empfehlung_key in AP_WIDGET_KEYS.items():
            st.session_state[widget_key] = int(empfehlung[empfehlung_key])

    def _ap_input_row(label, help_text, empfohlen, key, note=None):
        """Zeigt Label und Empfehlung links und ein Zahlenfeld rechts an.

        Der Wert lebt in ``st.session_state[key]``; `number_input` bekommt deshalb
        bewusst kein `value` - sonst würde ein neu gesetzter Empfehlungswert
        stillschweigend ignoriert, sobald der Key einmal existiert.
        """
        st.session_state.setdefault(key, int(empfohlen))
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"**{label}**", help=help_text)
            st.caption(f"Empfehlung: {empfohlen:.0f}")
            if note:
                st.caption(note)
        return c2.number_input(
            label,
            min_value=0,
            step=1,
            key=key,
            label_visibility="collapsed",
        )

    shared_ap = _ap_input_row(
        "Shared",
        "Anzahl geteilter Standardarbeitsplätze (Sharing-Pool). Die Empfehlung "
        "minimiert genau diese Zahl, soweit die Risikovorgaben es zulassen.",
        empfehlung["shared_ap"],
        "std_shared",
    )
    zugewiesen_ap = _ap_input_row(
        "Zugewiesen",
        "Anzahl fest zugewiesener (fixer) Arbeitsplätze, kein Sharing. Durch die "
        "Fix-AP-Angaben der Profile vorgegeben und daher keine freie Grösse.",
        empfehlung["zugewiesen_ap"],
        "std_zugewiesen",
    )
    arbeitsmoeglichkeiten = _ap_input_row(
        "Arbeitsmöglichkeiten",
        "Zusätzliche flexible Arbeitsmöglichkeiten (z.B. Touchdown, Fokusräume, "
        "Lounge). Sie fangen Bedarf auf, den die Standardarbeitsplätze nicht "
        "decken - und verbessern damit Risikokennwert 2, verschlechtern aber "
        "Risikokennwert 1.",
        empfehlung["arbeitsmoeglichkeiten"],
        "std_arbeitsmoeglichkeiten",
    )
    sekundaer_ap = _ap_input_row(
        "Sekundärarbeitsplätze",
        "Arbeitsplätze in anderen Flächentypen (z.B. Cafeteria, Lounge). Die "
        "Empfehlung wählt so viele, dass der absolute Jahrespeak gerade noch "
        "gedeckt ist.",
        empfehlung["sekundaer_ap"],
        "std_sekundaer",
        note="m²-Bedarf in anderen Flächentypen enthalten",
    )

    # ---------------------------
    # Risikokennwerte
    # ---------------------------
    st.subheader("Risikokennwerte")
    st.caption(f"Bemessungsgrundlage: {basis_text}.")

    reserve = compute_reserve_am_jahrespeak(
        tagespeak_stats["max_daily_peak"],
        shared_ap,
        zugewiesen_ap,
        arbeitsmoeglichkeiten,
        sekundaer_ap,
    )
    ap_args = (slot_totals, shared_ap, zugewiesen_ap, arbeitsmoeglichkeiten)
    tage_mit_arbeitsmoeglichkeit = compute_tage_ohne_standard_mit_arbeitsmoeglichkeit(
        *ap_args,
        threshold=risk_threshold,
        replication=basis_replication,
        quantile=basis_quantil,
    )
    tage_mit_sekundaer = compute_tage_ohne_standard_und_arbeitsmoeglichkeit(
        *ap_args,
        threshold=risk_threshold,
        replication=basis_replication,
        quantile=basis_quantil,
    )
    # Mittel über alle Replikationen - nur zur Einordnung, wie weit die gewählte
    # Bemessungsgrundlage über einem durchschnittlichen Jahr liegt.
    tage_mit_arbeitsmoeglichkeit_avg = (
        compute_tage_ohne_standard_mit_arbeitsmoeglichkeit(
            *ap_args, threshold=risk_threshold
        )
    )
    tage_mit_sekundaer_avg = compute_tage_ohne_standard_und_arbeitsmoeglichkeit(
        *ap_args, threshold=risk_threshold
    )

    st.metric(
        "Verbleibende freie Einzel-APs bei absolutem Jahrespeak",
        f"{reserve:+.0f}",
        help=(
            "Alle Einzelarbeitsplätze (Standard, Arbeitsmöglichkeiten, Sekundär) "
            "abzüglich des absoluten Belegungs-Jahrespeaks. "
            "Positiv = Reserve, negativ = Überlastung."
        ),
    )

    def _risk_metric(col, title, help_text, wert, grenze, mittel):
        """Ein Risikokennwert mit Vorgabe-Abgleich und Mittel über alle Läufe."""
        col.markdown(f"**{title}**", help=help_text)
        col.caption("Anzahl Tage pro Jahr mit nennenswerter Einschränkung")
        col.metric(" ", f"{wert:.0f}", label_visibility="collapsed")
        col.caption(
            f"{'✅' if wert <= grenze else '⚠️'} Vorgabe: max. {grenze:.0f} Tage"
            f" · Ø über alle Läufe: {mittel:.1f}"
        )

    threshold_pct = f"{risk_threshold:.1%}"
    c1, c2 = st.columns(2)
    _risk_metric(
        c1,
        "Personenstunden ohne Standard-AP, aber mit Arbeitsmöglichkeit",
        "Anzahl Tage pro Jahr mit nennenswerter Einschränkung: an mehr als "
        f"{threshold_pct} der Einzel-AP-Bedarfsstunden dieses Tages ist kein "
        "Standardarbeitsplatz, aber eine Arbeitsmöglichkeit verfügbar.",
        tage_mit_arbeitsmoeglichkeit,
        max_tage_ohne_standard,
        tage_mit_arbeitsmoeglichkeit_avg,
    )
    _risk_metric(
        c2,
        "Personenstunden ohne Alternative zur Nutzung eines Sekundär-APs",
        "Anzahl Tage pro Jahr mit nennenswerter Einschränkung: an mehr als "
        f"{threshold_pct} der Einzel-AP-Bedarfsstunden dieses Tages ist weder ein "
        "Standardarbeitsplatz noch eine Arbeitsmöglichkeit, aber ein "
        "Sekundärarbeitsplatz verfügbar.",
        tage_mit_sekundaer,
        max_tage_ohne_alternative,
        tage_mit_sekundaer_avg,
    )

    with st.expander("Sensitivität der Standardarbeitsplätze"):
        st.caption(
            "Risikokennwerte auf der gewählten Bemessungsgrundlage, wenn die "
            "Standardarbeitsplätze um wenige Plätze von der Empfehlung abweichen "
            "(Arbeitsmöglichkeiten unverändert auf dem empfohlenen Wert)."
        )
        st.dataframe(
            pd.DataFrame(empfehlung["sensitivity"]).rename(
                columns={
                    "standard_ap": "Standard-AP",
                    "shared_ap": "davon Shared",
                    "arbeitsmoeglichkeiten": "Arbeitsmöglichkeiten",
                    "tage_ohne_standard": "Tage Risikokennwert 1",
                    "tage_ohne_alternative": "Tage Risikokennwert 2",
                    "empfehlung": "Empfehlung",
                }
            ),
            hide_index=True,
            width="stretch",
        )
