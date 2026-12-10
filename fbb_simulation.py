"""Monte-Carlo-Simulation der Arbeitsplatz- und Meetingraum-Nachfrage eines Büros.

Das Modell zieht je Simulationsdurchlauf ("Replikation") für jede Organisations-
einheit ein synthetisches Präsenzmuster und daraus die Nachfrage nach Einzel-
arbeitsplätzen und Meetingräumen:

1. **Beschäftigungsgrade** (`draw_bgs`) werden auf einem Raster so gezogen, dass
   der Mittelwert dem Zielwert des Profils entspricht.
2. **Arbeitswochen** (`sample_working_weeks_vectorized`) und **Halbtags-Kategorien**
   (`build_category_mask_vectorized`) werden gewichtet ohne Zurücklegen gezogen;
   daraus ergibt sich ein Präsenzraster je Mitarbeitendem und Halbtag.
3. **Balancing** (`adjust_presence_to_targets`) trimmt dieses Raster gegen Wochen-
   und Halbtagsziele, bis beide innerhalb der Toleranz liegen.
4. **Meetings** (`generate_meetings`, `_assign_meetings_numpy`) werden je Tag aus
   dem Personenstunden-Budget synthetisiert und anwesenden Mitarbeitenden
   zugewiesen. Längere Meetings lösen "Cleardesk" aus - der Arbeitsplatz wird
   währenddessen freigegeben.
5. **Auswertung**: Tagespeaks der Einzelarbeitsplätze, benötigte Meetingräume
   (`compute_required_rooms`) und Risikokennwerte
   (`compute_reserve_am_jahrespeak` und die beiden `compute_tage_ohne_*`).

Zeitraster: Arbeitstage Mo-Fr, 08:00-17:00 in 18 Slots zu 30 Minuten
(9 am / 9 pm, siehe `TIMES_DAY`).

Einstiegspunkte
---------------
`run_simulation`
    Speichersparende Variante; liefert Tagespeaks, Meetings und optional die
    über alle Einheiten aggregierten Slot-Summen. Wird vom Streamlit-Dashboard
    (`streamlit_app.py`) verwendet.
`run_simulation_alldata`
    Gleiches Modell, aber mit Detailausgabe je Mitarbeitendem/Tag/Slot - deutlich
    speicherintensiver, gedacht für explorative Analysen.

Beide Varianten teilen sich denselben Simulationskern (`_simulate_unit`) und
liefern daher bei gleichem Seed und gleichen Parametern identische Ziehungen.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -------------------------------------------------
# Typen & Datenklassen
# -------------------------------------------------


#: Rückgabe von `run_simulation`: (peaks_df, all_meetings).
SimulationResult = Tuple[pd.DataFrame, pd.DataFrame]

#: Rückgabe von `run_simulation` mit ``return_slot_totals=True``:
#: (peaks_df, all_meetings, slot_totals_df).
SimulationResultWithSlots = Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


@dataclass(frozen=True)
class Calendar:
    """Vorberechnete Kalenderachsen für einen Simulationszeitraum.

    Alle Arrays teilen sich dieselbe Reihenfolge der Arbeitstage (`work_dates`).
    Felder mit Suffix `_half` sind auf das Halbtagsraster (2 Einträge je Tag,
    am/pm) aufgelöst, `times_day` auf das 30-Minuten-Slotraster eines Tages.
    """

    work_dates: pd.DatetimeIndex  # (n_days,) Arbeitstage Mo-Fr
    n_days: int
    iso_weeks_per_day: np.ndarray  # (n_days,) int ISO-Kalenderwoche
    dow_idx: np.ndarray  # (n_days,) int Wochentag 0..4
    weekday_codes_per_day: np.ndarray  # (n_days,) str "mon".."fri"
    slot_cat_idx_half: np.ndarray  # (2*n_days,) int Index der Halbtags-Kategorie
    slot_weeknums_half: np.ndarray  # (2*n_days,) int ISO-Kalenderwoche
    halfday_one_day: np.ndarray  # (18,) str ["am"*9 + "pm"*9]
    times_day: np.ndarray  # (18,) float Slot-Startzeiten


@dataclass(frozen=True)
class _MeetingDists:
    """Meeting-Verteilungen als (Werte, Wahrscheinlichkeiten)-Paare für `rng.choice`."""

    size_vals: np.ndarray
    size_probs: np.ndarray
    dur_vals: np.ndarray
    dur_probs: np.ndarray
    start_vals: np.ndarray
    start_probs: np.ndarray


@dataclass(frozen=True)
class _UnitSimulation:
    """Rohergebnis der Simulation einer Organisationseinheit für eine Replikation.

    Die Slot-Arrays haben alle die Form (E, D, S) = (Mitarbeitende, Arbeitstage,
    18 Slots pro Tag) und sind 0/1-kodiert.
    """

    calendar: Calendar
    bgs: np.ndarray  # (E,) float Beschäftigungsgrade
    present: np.ndarray  # (E,D,S) int8 anwesend
    meeting: np.ndarray  # (E,D,S) int8 in einem Meeting
    meeting_id: np.ndarray  # (E,D,S) int32 Meeting-ID, sonst -1
    einzel_ap: np.ndarray  # (E,D,S) int8 belegt einen Einzelarbeitsplatz
    cleardesk: np.ndarray  # (E,D,S) int8 Platz während Meeting freigegeben
    consec_meeting_slots: np.ndarray  # (E,D,S) int Länge des Meeting-Segments


# -------------------------------------------------
# Globale Konstanten (Slot-/Zeitraster)
# -------------------------------------------------

SLOT_LEN_HOURS: float = 0.5
SLOTS_PER_HALFDAY: int = 9
SLOTS_PER_DAY: int = 18

DAY_CODES = np.array(["mon", "tue", "wed", "thu", "fri"], dtype=object)

SLOTS_AM = np.arange(8.0, 12.5, 0.5)
SLOTS_PM = np.arange(12.5, 17.0, 0.5)
TIMES_DAY = np.concatenate([SLOTS_AM, SLOTS_PM])
CUT_OFF_QUANTILE = 0.2  # (ohne die 20% tiefsten Peaks)

# -------------------------------------------------
# Kalender & Vorbereitung
# -------------------------------------------------


def prepare_calendar(
    start: date,
    end: date,
    week_factor: Dict[str, float],
) -> Tuple[Calendar, Dict[str, int], np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Baut die Kalenderachsen und die Halbtags-Kategorien für einen Zeitraum.

    Halbtags-Kategorien sind die 10 Kombinationen aus Wochentag und am/pm
    (``mon_am``, ``mon_pm``, ...). Ihre Wahrscheinlichkeiten stammen aus
    `week_factor` und werden je zur Hälfte auf Vormittag und Nachmittag verteilt.

    Parameters
    ----------
    start, end : date
        Grenzen des Zeitraums; Wochenendtage werden verworfen.
    week_factor : dict
        Relatives Präsenzgewicht je Wochentag ('mon'..'fri'); wird hier normalisiert.

    Returns
    -------
    tuple
        ``(calendar, halfday_to_idx, am_idx_map, pm_idx_map, halfdays, halfday_probs)``
        - `halfday_to_idx` ordnet einem Kategorie-Label seinen Spaltenindex zu,
        - `am_idx_map`/`pm_idx_map` bilden einen Wochentagsindex (0..4) auf diese
          Spalte ab,
        - `halfdays`/`halfday_probs` sind die Labels und ihre Wahrscheinlichkeiten.
    """
    all_dates = pd.date_range(start=start, end=end, freq="D")
    work_dates = all_dates[all_dates.weekday < 5]
    n_days = len(work_dates)

    iso_weeks_per_day = work_dates.isocalendar().week.to_numpy().astype(int)
    dow_idx = work_dates.dayofweek.to_numpy()
    weekday_codes_per_day = DAY_CODES[dow_idx]

    week_factor_halfdays = {d: {"am": 0.5, "pm": 0.5} for d in week_factor}
    halfday_distribution = {
        f"{d}_{p}": week_factor[d] * pf
        for d in week_factor
        for p, pf in week_factor_halfdays[d].items()
    }
    halfdays = list(halfday_distribution.keys())
    halfday_probs = np.array(list(halfday_distribution.values()), dtype=float)
    halfday_probs /= halfday_probs.sum()

    halfday_to_idx = {hd: i for i, hd in enumerate(halfdays)}
    am_idx_map = np.array([halfday_to_idx[f"{d}_am"] for d in DAY_CODES])
    pm_idx_map = np.array([halfday_to_idx[f"{d}_pm"] for d in DAY_CODES])

    slot_cat_idx_half = np.empty(2 * n_days, dtype=int)
    slot_cat_idx_half[0::2] = am_idx_map[dow_idx]
    slot_cat_idx_half[1::2] = pm_idx_map[dow_idx]

    slot_weeknums_half = np.repeat(iso_weeks_per_day, 2)

    halfday_one_day = np.array(
        [*(["am"] * SLOTS_PER_HALFDAY), *(["pm"] * SLOTS_PER_HALFDAY)], dtype=object
    )

    cal = Calendar(
        work_dates=work_dates,
        n_days=n_days,
        iso_weeks_per_day=iso_weeks_per_day,
        dow_idx=dow_idx,
        weekday_codes_per_day=weekday_codes_per_day,
        slot_cat_idx_half=slot_cat_idx_half,
        slot_weeknums_half=slot_weeknums_half,
        halfday_one_day=halfday_one_day,
        times_day=TIMES_DAY,
    )

    return cal, halfday_to_idx, am_idx_map, pm_idx_map, halfdays, halfday_probs


def build_week_weighting_from_weeks(
    weeks: Iterable[int], weight: float, *, base: Optional[Mapping[int, float]] = None
) -> Dict[int, float]:
    """Erzeugt oder ergänzt eine ``{ISO-Woche: Gewicht}``-Zuordnung mit festem Gewicht.

    Wochen ausserhalb des gültigen ISO-Bereichs 1..53 werden ignoriert. `base` wird
    kopiert, nicht verändert.
    """
    out: Dict[int, float] = dict(base) if base else {}
    w = float(weight)
    for kw in weeks:
        if 1 <= int(kw) <= 53:
            out[int(kw)] = w
    return out


def scale_week_weighting(
    base: Optional[Mapping[int, float]], factors: Mapping[int, float]
) -> Dict[int, float]:
    """Multipliziert das Gewicht der angegebenen ISO-Wochen mit einem Faktor.

    Wochen, die in `base` fehlen, starten beim Basiswert 1.0. Wochen ausserhalb
    1..53 werden ignoriert. `base` wird kopiert, nicht verändert.
    """
    out: Dict[int, float] = dict(base) if base else {}
    for week, factor in factors.items():
        if 1 <= int(week) <= 53:
            out[int(week)] = float(out.get(int(week), 1.0)) * float(factor)
    return out


# -------------------------------------------------
# Ziehung der Beschäftigungsgrade (quantisiert)
# -------------------------------------------------


def draw_bgs(
    rng: np.random.Generator,
    num_employees: int,
    target_rate: float,
    min_bg: float,
    max_bg: float,
    step_bg: float,
    tolerance: float,
    max_trials: int = 1000,
) -> np.ndarray:
    """Zieht Beschäftigungsgrade (BG) auf einem quantisierten Raster.

    Die Werte stammen aus ``min_bg..max_bg`` in Schritten von `step_bg`, gewichtet
    mit einem Dreieckskern um `target_rate`. Es wird so lange neu gezogen, bis der
    Mittelwert der Stichprobe innerhalb von `tolerance` um den Zielwert liegt; ist
    `max_trials` erschöpft, wird die letzte Ziehung schrittweise um je ein
    Rasterelement nachjustiert, bis die Lücke geschlossen ist.

    Returns
    -------
    np.ndarray
        Form (num_employees,) mit den Beschäftigungsgraden.
    """
    if num_employees == 0:
        return np.empty(0, dtype=float)

    values = np.arange(min_bg, max_bg + step_bg / 2, step_bg)
    probs = np.maximum(0.0, 1.0 - np.abs(values - target_rate) / (max_bg - min_bg))
    if probs.sum() == 0:
        probs = np.ones_like(values, dtype=float)
    probs = probs / probs.sum()

    bgs: Optional[np.ndarray] = None
    for _ in range(max_trials):
        bgs = rng.choice(values, size=num_employees, replace=True, p=probs)
        if abs(bgs.mean() - target_rate) <= tolerance:
            return bgs

    if bgs is None or bgs.size == 0:
        return np.empty(0, dtype=float)

    # Mittelwert minimal nachjustieren, ohne das Raster zu verlassen
    diff = target_rate - bgs.mean()
    steps_needed = int(round(diff / step_bg * num_employees))
    if steps_needed > 0:
        idxs = np.where(bgs < max_bg)[0]
        if idxs.size:
            chosen = rng.choice(idxs, size=min(steps_needed, idxs.size), replace=False)
            bgs[chosen] = np.clip(bgs[chosen] + step_bg, min_bg, max_bg)
    elif steps_needed < 0:
        idxs = np.where(bgs > min_bg)[0]
        if idxs.size:
            chosen = rng.choice(idxs, size=min(-steps_needed, idxs.size), replace=False)
            bgs[chosen] = np.clip(bgs[chosen] - step_bg, min_bg, max_bg)
    return bgs


# -------------------------------------------------
# Vektorisierte Ziehungs-Helfer
# -------------------------------------------------


def _topk_mask_per_row(scores: np.ndarray, k_per_row: np.ndarray) -> np.ndarray:
    """Boolesche Maske der `k_per_row` grössten Werte je Zeile.

    Umgesetzt über einmaliges Sortieren je Zeile und einen Schwellwert - schneller
    als eine Schleife mit argpartition je Zeile. Werte exakt auf dem Schwellwert
    können mehr als k Treffer je Zeile ergeben; bei stetigen Scores (Gumbel-Rauschen)
    ist das vernachlässigbar.
    """
    n_rows, n_cols = scores.shape
    k = np.clip(k_per_row.astype(int), 0, n_cols)
    if n_cols == 0 or n_rows == 0:
        return np.zeros_like(scores, dtype=bool)
    sort_scores = np.sort(scores, axis=1)
    idx = n_cols - k
    thresh = np.full(n_rows, np.inf, dtype=scores.dtype)
    take = idx < n_cols
    thresh[take] = sort_scores[np.arange(n_rows)[take], idx[take]]
    return scores >= thresh[:, None]


def sample_working_weeks_vectorized(
    rng: np.random.Generator,
    iso_weeks: np.ndarray,
    week_weights: np.ndarray,
    num_employees: int,
    weeks_not_working: int,
) -> np.ndarray:
    """Zieht die Arbeitswochen aller Mitarbeitenden, gewichtet und ohne Zurücklegen.

    Nutzt den Gumbel-Top-k-Trick: Gumbel-Rauschen auf die logarithmierten Gewichte
    addieren und die k grössten nehmen entspricht gewichtetem Ziehen ohne
    Zurücklegen, läuft aber vektorisiert über alle Mitarbeitenden gleichzeitig.

    Returns
    -------
    np.ndarray
        Form (num_employees, 54) bool, indiziert nach ISO-Wochennummer; True, wo
        die Person in dieser Woche arbeitet.
    """
    total_weeks = int(iso_weeks.size)
    weeks_working = max(0, total_weeks - int(weeks_not_working))

    week_map = np.zeros((num_employees, 54), dtype=bool)
    if weeks_working == 0 or total_weeks == 0 or num_employees == 0:
        return week_map

    logp = np.full(total_weeks, -np.inf, dtype=float)
    pos = week_weights > 0
    logp[pos] = np.log(week_weights[pos])

    g = rng.gumbel(size=(num_employees, total_weeks))
    scores = logp[None, :] + g

    if weeks_working >= total_weeks:
        chosen_cols = [np.arange(total_weeks)] * num_employees
    else:
        k_vec = np.full(num_employees, weeks_working, dtype=int)
        mask = _topk_mask_per_row(scores, k_vec)
        chosen_cols = [np.flatnonzero(mask[i]) for i in range(num_employees)]

    for i, cols in enumerate(chosen_cols):
        week_map[i, iso_weeks[cols]] = True
    return week_map


def build_category_mask_vectorized(
    rng: np.random.Generator,
    num_employees: int,
    bgs: np.ndarray,
    n_cats: int,
    halfday_probs: np.ndarray,
) -> np.ndarray:
    """Wählt die Halbtags-Kategorien aus, an denen eine Person anwesend ist.

    Die Anzahl Kategorien je Person folgt dem Beschäftigungsgrad
    (``k_i = round(bg_i * 10)``, d.h. 100% deckt alle 10 Halbtage einer Woche ab);
    welche Kategorien gezogen werden, richtet sich nach `halfday_probs` - über
    denselben Gumbel-Top-k-Trick wie in `sample_working_weeks_vectorized`.

    Returns
    -------
    np.ndarray
        Form (num_employees, n_cats) bool.
    """
    if num_employees == 0 or n_cats == 0:
        return np.zeros((num_employees, n_cats), dtype=bool)
    k_per_row = np.rint(bgs * 10).astype(int)
    logp = np.full(n_cats, -np.inf, dtype=float)
    pos = halfday_probs > 0
    logp[pos] = np.log(halfday_probs[pos])
    scores = logp[None, :] + rng.gumbel(size=(num_employees, n_cats))
    return _topk_mask_per_row(scores, k_per_row)


# -------------------------------------------------
# Präsenz-Balancing (Wochen & Kategorien)
# -------------------------------------------------


def adjust_presence_to_targets(
    present_half: np.ndarray,
    *,
    week_weights: np.ndarray,
    total_slots_unit: int,
    office_share: float,
    rate_variability: float,
    slot_weeknums_half: np.ndarray,
    slot_cat_idx_half: np.ndarray,
    targets: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 10,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Balanciert `present_half` gegen Wochen- und Kategorienziele mit Toleranzen.

    Überzählige Präsenz-Halbtage werden iterativ zufällig entfernt, bis sowohl die
    Wochensummen als auch die Halbtags-Kategoriensummen innerhalb der Toleranz
    (`rate_variability`) liegen oder `max_iter` erreicht ist. Es wird nur getrimmt,
    nie ergänzt - die Ziele sind Obergrenzen.

    Parameters
    ----------
    present_half : np.ndarray
        (E, 2*n_days) bool - wird in place verändert und zurückgegeben.
    week_weights : np.ndarray
        Normalisierte Gewichte je Woche; definieren die Wochenziele.
    total_slots_unit : int
        Gesamtzahl möglicher Präsenz-Halbtage der Einheit.
    office_share : float
        Anteil der Arbeitszeit im Büro.
    rate_variability : float
        Relative Toleranz um die Ziele.
    slot_weeknums_half : np.ndarray
        (2*n_days,) - **muss** 0..(n_weeks-1) kodieren, nicht ISO-Wochen direkt.
    slot_cat_idx_half : np.ndarray
        (2*n_days,) Index der Halbtags-Kategorie je Spalte.
    targets : np.ndarray
        (n_cats,) Zielsummen je Halbtags-Kategorie.

    Returns
    -------
    tuple[np.ndarray, dict]
        Das balancierte Raster und Kennzahlen (Ziele, Toleranzen, erreichte Summen
        je Halbtag/Woche/Kategorie).
    """
    if present_half.dtype != np.bool_:
        raise ValueError("present_half muss bool dtype haben.")

    n_weeks = int(len(week_weights))
    n_cats = int(targets.size)

    week_targets = np.rint(
        week_weights * float(total_slots_unit) * float(office_share)
    ).astype(np.int32)
    week_tolerance = (week_targets * float(rate_variability)).astype(np.int32)
    halfday_tolerance = (targets * float(rate_variability)).astype(np.int32)

    week_of_col = slot_weeknums_half.astype(np.int32, copy=False)
    cat_of_col = slot_cat_idx_half.astype(np.int32, copy=False)

    def _counts(present: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zählt die belegten Halbtage je Spalte, je Woche und je Kategorie."""
        per_half = present.sum(axis=0).astype(np.int32, copy=False)
        per_week = np.bincount(week_of_col, weights=per_half, minlength=n_weeks).astype(
            np.int32, copy=False
        )
        per_cat = np.bincount(cat_of_col, weights=per_half, minlength=n_cats).astype(
            np.int32, copy=False
        )
        return per_half, per_week, per_cat

    def _trim_by_group(
        present: np.ndarray,
        group_of_col: np.ndarray,
        extras: np.ndarray,
        tolerance: np.ndarray,
    ) -> int:
        """Entfernt zufällig Präsenz-Halbtage aus Gruppen, die ihr Ziel überschreiten.

        Betroffen sind nur Gruppen mit `extras > tolerance`; dort werden so viele
        gesetzte Einträge zurückgesetzt, wie die Gruppe über dem Ziel liegt.
        `present` wird in place verändert.

        Returns
        -------
        int
            Anzahl insgesamt entfernter Halbtage.
        """
        rows, cols = present.nonzero()
        groups_to_trim = np.flatnonzero(extras > tolerance)
        removed_total = 0
        if groups_to_trim.size == 0 or rows.size == 0:
            return 0

        col_groups = group_of_col[cols]

        for g in groups_to_trim:
            idxs = np.flatnonzero(col_groups == g)
            if idxs.size == 0:
                continue
            n_remove = int(min(int(extras[g]), idxs.size))
            if n_remove <= 0:
                continue
            pick_local = rng.choice(idxs.size, size=n_remove, replace=False)
            sel = idxs[pick_local]
            r = rows[sel]
            c = cols[sel]
            # Warum inplace? Vermeidet Allokationen
            present[r, c] = False
            removed_total += n_remove
        return removed_total

    per_half, per_week, per_cat = _counts(present_half)
    for _ in range(int(max_iter)):
        extra_week = per_week - week_targets
        removed_w = _trim_by_group(
            present_half, week_of_col, extra_week, week_tolerance
        )
        if removed_w:
            per_half, per_week, per_cat = _counts(present_half)

        extra_cat = per_cat - targets.astype(np.int32, copy=False)
        removed_c = _trim_by_group(
            present_half, cat_of_col, extra_cat, halfday_tolerance
        )
        if removed_c:
            per_half, per_week, per_cat = _counts(present_half)

        if np.all(np.abs(per_week - week_targets) <= week_tolerance) and np.all(
            np.abs(per_cat - targets) <= halfday_tolerance
        ):
            break

    metrics = {
        "week_targets": week_targets,
        "week_tolerance": week_tolerance,
        "halfday_tolerance": halfday_tolerance,
        "present_sum_per_half": per_half,
        "present_sum_per_week": per_week,
        "counts_by_cat": per_cat,
    }
    return present_half, metrics


# -------------------------------------------------
# Meetings (Verteilungen werden übergeben)
# -------------------------------------------------


def generate_meetings(
    rng: np.random.Generator,
    total_hours: float,
    size_vals: np.ndarray,
    size_probs: np.ndarray,
    dur_vals: np.ndarray,
    dur_probs: np.ndarray,
    start_vals: np.ndarray,
    start_probs: np.ndarray,
    *,
    batch_draws: int = 100,
    max_batches: int = 1000,
) -> np.ndarray:
    """Zieht die Meetings eines Tages, bis das Personenstunden-Budget ausgeschöpft ist.

    Die Meetings werden blockweise gezogen (je `batch_draws`), Meetings über 17:00
    hinaus werden verworfen. Reicht ein Block nicht, um `total_hours` zu
    überschreiten (grosse Einheiten), wird nachgezogen - es gibt also keine feste
    Obergrenze der Meetings je Tag. Vom Ergebnis wird bis einschliesslich des
    ersten Meetings behalten, das `total_hours` überschreitet (so wird das Budget
    nicht systematisch unterschritten). Genügt der erste Block, ist das Ergebnis
    identisch zur früheren Einzelziehung.

    Returns
    -------
    np.ndarray
        Form (M, 5) mit den Spalten ``size, duration, person_hours, start, end``.
    """
    if total_hours <= 0:
        return np.empty((0, 5), dtype=float)

    chunks = []
    drawn_hours = 0.0
    for _ in range(max_batches):
        sizes = rng.choice(size_vals, size=batch_draws, p=size_probs)
        durations = rng.choice(dur_vals, size=batch_draws, p=dur_probs)
        starts = rng.choice(start_vals, size=batch_draws, p=start_probs)
        valid = starts + durations <= 17.0
        chunk = (sizes[valid], durations[valid], starts[valid])
        chunks.append(chunk)
        drawn_hours += float(np.sum(chunk[0] * chunk[1]))
        if drawn_hours > total_hours:
            break

    sizes = np.concatenate([c[0] for c in chunks])
    durations = np.concatenate([c[1] for c in chunks])
    starts = np.concatenate([c[2] for c in chunks])
    ends = starts + durations
    if sizes.size == 0:
        return np.empty((0, 5), dtype=float)

    person_hours = sizes * durations
    cum = np.cumsum(person_hours)

    keep = cum <= total_hours
    if np.any(~keep):
        keep[np.argmax(~keep)] = True
    if not np.any(keep):
        return np.empty((0, 5), dtype=float)

    return np.stack(
        [sizes[keep], durations[keep], person_hours[keep], starts[keep], ends[keep]],
        axis=1,
    )


# -------------------------------------------------
# Meeting-Zuweisung & Cleardesk (rein NumPy)
# -------------------------------------------------


def _assign_meetings_numpy(
    rng: np.random.Generator,
    it: int,
    present: np.ndarray,  # (E,D,S) int8/bool
    meeting: np.ndarray,  # (E,D,S) int8
    meeting_id: np.ndarray,  # (E,D,S) int32
    time_to_idx: Dict[float, int],  # times_day -> slot index, gebaut vom Aufrufer
    unit: str,
    day_idx: int,
    date_ts: pd.Timestamp,
    next_meeting_id: int,
    meeting_records: List[List[object]],
    meetings: np.ndarray,  # (M,5)
) -> Tuple[int, List[List[object]]]:
    """Weist die Meetings eines Tages anwesenden Mitarbeitenden zu.

    Jedes Meeting aus `meetings` erhält zufällig ausgewählte Mitarbeitende, die
    über die volle Meetingdauer anwesend und noch nicht verplant sind. Reichen die
    verfügbaren Mitarbeitenden nicht für die volle Teilnehmerzahl, findet das
    Meeting mit weniger Teilnehmenden statt.

    `meeting`, `meeting_id` und `meeting_records` werden in place ergänzt.

    Returns
    -------
    tuple[int, list]
        Nächste freie Meeting-ID und die (identische) Liste der Meeting-Records.
    """
    if meetings.size == 0:
        return next_meeting_id, meeting_records

    # .tolist() einmalig: Iteration über native Python-Zahlen statt über
    # NumPy-Zeilen/-Skalare je Meeting spart pro Aufruf spürbar Overhead
    # (identisches Ergebnis, da unten ohnehin sofort wieder float()/int() folgt).
    for size, dur, ph, start, end in meetings.tolist():
        s_idx = time_to_idx.get(float(start))
        e_idx = time_to_idx.get(float(end))
        if s_idx is None or e_idx is None:
            continue
        need_slots = e_idx - s_idx
        if need_slots <= 0:
            continue

        # present/meeting sind 0/1-Arrays (int8/bool): "present & (1-meeting)" ist
        # elementweise identisch zu "present.astype(bool) & (meeting == 0)",
        # spart aber je Meeting einen Vergleich und eine Typumwandlung.
        window = present[:, day_idx, s_idx:e_idx] & (
            1 - meeting[:, day_idx, s_idx:e_idx]
        )
        if window.size == 0:
            continue
        avail_full = window.all(axis=1)
        emp_candidates = np.flatnonzero(avail_full)
        if emp_candidates.size == 0:
            continue

        choose_n = min(int(size), emp_candidates.size)
        chosen = rng.choice(emp_candidates, size=choose_n, replace=False)

        meeting[chosen, day_idx, s_idx:e_idx] = 1
        meeting_id[chosen, day_idx, s_idx:e_idx] = next_meeting_id

        meeting_records.append(
            [
                it,
                int(next_meeting_id),
                unit,
                date_ts,
                int(date_ts.isocalendar().week),
                int(size),
                float(dur),
                float(ph),
                float(start),
                float(end),
            ]
        )
        next_meeting_id += 1

    return next_meeting_id, meeting_records


def _run_lengths_meeting_segments(m: np.ndarray) -> np.ndarray:
    """Länge des zusammenhängenden Meeting-Segments, in dem jeder Slot liegt.

    Für ein (E,D,S)-Array liefert das Ergebnis an jeder Position die Länge des
    Blocks aufeinanderfolgender 1er, zu dem der Slot gehört (0-Slots erhalten -1).
    Basis für die Cleardesk-Regel: nur ausreichend lange Meetings geben den
    Arbeitsplatz frei.
    """
    m_bool = m.astype(bool)
    c1 = np.cumsum(m_bool, axis=2)
    z1 = np.maximum.accumulate(np.where(~m_bool, c1, 0), axis=2)
    left = c1 - z1

    mr = m_bool[..., ::-1]
    c2 = np.cumsum(mr, axis=2)
    z2 = np.maximum.accumulate(np.where(~mr, c2, 0), axis=2)
    right = (c2 - z2)[..., ::-1]

    return left + right - 1


# -------------------------------------------------
# Auswertungs-Helfer
# -------------------------------------------------


def compute_meeting_room_size(
    all_meetings: pd.DataFrame,
    room_cap: Mapping[str, float],
    *,
    overflow_label: str = "unbekannt",
    categories: Optional[List[str]] = None,
) -> pd.Categorical:
    """Ordnet jedem Meeting anhand seiner Teilnehmerzahl eine Raumklasse zu.

    `room_cap` gibt die maximale Teilnehmerzahl je Klasse an, z.B.
    ``{"klein": 4, "mittel": 8, "gross": 16}``. Jedes Meeting erhält die kleinste
    Klasse, in die es noch passt; alles oberhalb der grössten Kapazität bekommt
    `overflow_label`.

    Parameters
    ----------
    all_meetings : DataFrame
        Benötigt die Spalte 'size'.
    room_cap : Mapping[str, float]
        Klassenlabel -> maximale Teilnehmerzahl. Die Reihenfolge spielt keine
        Rolle, die Klassen werden nach Kapazität sortiert.
    overflow_label : str
        Label für Meetings, die jede Kapazität überschreiten.
    categories : list[str] | None
        Explizite Kategorienreihenfolge des Ergebnisses; standardmässig nach
        Kapazität sortiert, gefolgt vom Overflow-Label.

    Returns
    -------
    pd.Categorical
        Ein Label je Zeile von `all_meetings`.
    """
    size = np.asarray(all_meetings["size"], dtype=float)

    # Klassen aufsteigend nach Kapazität sortieren
    items = sorted(
        ((str(k), float(v)) for k, v in room_cap.items()), key=lambda kv: kv[1]
    )
    if not items:
        # keine Klassen definiert -> alles ist Overflow
        out = np.full(size.shape, overflow_label, dtype=object)
        cats = [overflow_label] if categories is None else categories
        return pd.Categorical(out, categories=cats)

    labels = np.array([k for k, _ in items], dtype=object)
    caps = np.array([v for _, v in items], dtype=float)

    # erste Klasse mit Kapazität >= Teilnehmerzahl
    idx = np.searchsorted(caps, size, side="left")

    out = np.full(size.shape, overflow_label, dtype=object)
    in_range = idx < caps.size
    if np.any(in_range):
        out[in_range] = labels[idx[in_range]]

    if categories is None:
        cats = list(labels.tolist()) + [overflow_label]
    else:
        cats = categories

    return pd.Categorical(out, categories=cats)


def compute_required_rooms(
    all_meetings: pd.DataFrame,
    *,
    slot_times: np.ndarray,
    by: Tuple[str, ...] = ("replication", "unit", "date", "meeting_room_size"),
    return_peak_time: bool = False,
) -> pd.DataFrame:
    """Ermittelt die benötigten Meetingräume als **Maximum gleichzeitiger** Meetings.

    Vektorisierter Line-Sweep über ein Differenzen-Array je Gruppe; ohne
    Python-Schleife über die Tage.

    Parameters
    ----------
    all_meetings : DataFrame
        Benötigt die Spalten aus `by` sowie 'start_time' und 'end_time'.
    slot_times : np.ndarray
        Sortierte *Startzeiten* der Slots (z.B. ``np.array([8.0, 8.5, ..., 16.5])``).
        Die Slotlänge wird aus den Abständen abgeleitet.
    by : tuple[str, ...], default ("replication","unit","date","meeting_room_size")
        Gruppierungsdimensionen, für die der Raumbedarf bestimmt wird.
    return_peak_time : bool, default False
        Wenn True, zusätzlich die Spalte 'peak_time' mit der Slot-Startzeit des
        Maximums.

    Returns
    -------
    DataFrame
        Spalten: *by*, ['peak_time',] 'required_rooms'.
    """
    if all_meetings.empty:
        cols = (
            list(by) + (["peak_time"] if return_peak_time else []) + ["required_rooms"]
        )
        return pd.DataFrame(columns=cols)

    # Pflichtspalten prüfen
    for col in ("start_time", "end_time", *by):
        if col not in all_meetings.columns:
            raise KeyError(f"all_meetings missing required column '{col}'")

    df = all_meetings.loc[:, list(by) + ["start_time", "end_time"]].copy()

    # Gruppen auf ganzzahlige Codes abbilden
    grp_vals = [df[k].to_numpy(copy=False) for k in by]
    mi = pd.MultiIndex.from_arrays(grp_vals, names=by)
    grp_codes, grp_uniques = pd.factorize(mi, sort=False)
    G = len(grp_uniques)

    # Slotraster & Slotlänge
    slot_times = np.asarray(slot_times, dtype=float)
    if slot_times.ndim != 1 or slot_times.size == 0:
        raise ValueError("slot_times must be a 1D non-empty array")
    n_slots = int(slot_times.size)
    slot_len = float(np.median(np.diff(slot_times))) if n_slots > 1 else 0.5

    # Zeiten in halboffene Slot-Intervalle [start_idx, end_idx) umrechnen
    start_arr = df["start_time"].to_numpy(float)
    end_arr = df["end_time"].to_numpy(float)
    s_idx = np.rint((start_arr - slot_times[0]) / slot_len).astype(int)
    dur_slots = np.rint((end_arr - start_arr) / slot_len).astype(int)
    e_idx = s_idx + dur_slots

    # auf die Rastergrenzen begrenzen
    s_idx = np.clip(s_idx, 0, n_slots)
    e_idx = np.clip(e_idx, 0, n_slots)

    # Differenzen-Array über alle Gruppen gleichzeitig
    stride = n_slots + 1
    starts_lin = grp_codes * stride + s_idx
    ends_lin = grp_codes * stride + e_idx

    # +1 bei jedem Start, -1 bei jedem Ende aufsummieren
    diff = np.bincount(starts_lin, minlength=G * stride) - np.bincount(
        ends_lin, minlength=G * stride
    )
    diff = diff.reshape(G, stride)

    occ = np.cumsum(diff, axis=1)[:, :n_slots]
    required = occ.max(axis=1)

    if return_peak_time:
        peak_idx = occ.argmax(axis=1)
        peak_time = slot_times[peak_idx]

    # Ergebnistabelle bauen
    out = pd.DataFrame(list(grp_uniques), columns=list(by))
    out["required_rooms"] = required.astype(int)
    if return_peak_time:
        out["peak_time"] = peak_time.astype(float)

    cols = list(by) + (["peak_time"] if return_peak_time else []) + ["required_rooms"]
    return out[cols]


# -------------------------------------------------
# Raumbelegung (Slotraster je Raum)
# -------------------------------------------------


def build_room_occupancy_slots(
    all_meetings: pd.DataFrame,
    *,
    slot_times: np.ndarray = TIMES_DAY,
    by: Tuple[str, ...] = ("replication", "weekNumber", "date", "meeting_room_size"),
    room_col: str = "room_id",
    include_idle: bool = False,
) -> pd.DataFrame:
    """Erzeugt aus `all_meetings` ein 30-Minuten-Belegungsraster je Raum.

    Die Funktion verteilt die Meetings je Gruppe auf eine minimale Anzahl Räume
    (Intervall-Färbung) und expandiert sie anschliessend in 30-Minuten-Slots.

    Parameters
    ----------
    all_meetings : DataFrame
        Benötigt die Spalten aus *by* sowie 'meeting_id', 'start_time', 'end_time'.
    slot_times : np.ndarray
        Startzeiten der Slots eines Arbeitstages (z.B. TIMES_DAY). Die Slotlänge
        wird aus den Abständen abgeleitet (Standard 0.5 h).
    by : tuple[str,...]
        Gruppierung für unabhängige Raum-Pools
        (Standard: replication/weekNumber/date/meeting_room_size).
    room_col : str
        Name der Ausgabespalte mit dem Raumindex je Gruppe (0..R-1).
    include_idle : bool
        Wenn True, werden auch leere Slots (busy=0) für jeden Raum ausgegeben.

    Returns
    -------
    DataFrame
        Spalten: *by*, room_col, 'time_idx', 'time_float', 'meeting_id', 'busy'
        (int8). Belegte Zeilen haben busy=1; bei `include_idle` haben leere Zeilen
        busy=0 und meeting_id=-1.
    """
    if all_meetings.empty:
        cols = list(by) + [room_col, "time_idx", "time_float", "meeting_id", "busy"]
        return pd.DataFrame(columns=cols)

    required = {c for c in (*by, "meeting_id", "start_time", "end_time")}
    missing = required - set(all_meetings.columns)
    if missing:
        raise KeyError(f"all_meetings missing required columns: {sorted(missing)}")

    df = all_meetings.loc[:, list(by) + ["meeting_id", "start_time", "end_time"]].copy()

    # Slotraster und Slotlänge
    slot_times = np.asarray(slot_times, dtype=float)
    if slot_times.ndim != 1 or slot_times.size == 0:
        raise ValueError("slot_times must be a 1D non-empty array")
    n_slots = int(slot_times.size)
    slot_len = float(np.median(np.diff(slot_times))) if n_slots > 1 else 0.5

    # Gruppen auf ganzzahlige Codes abbilden
    grp_vals = [df[k].to_numpy(copy=False) for k in by]
    mi = pd.MultiIndex.from_arrays(grp_vals, names=by)
    grp_codes, grp_uniques = pd.factorize(mi, sort=False)
    G = len(grp_uniques)

    # Zeiten in Slot-Indizes umrechnen
    start_arr = df["start_time"].to_numpy(float)
    end_arr = df["end_time"].to_numpy(float)
    s_idx = np.rint((start_arr - slot_times[0]) / slot_len).astype(int)
    e_idx = np.rint((end_arr - slot_times[0]) / slot_len).astype(int)  # half-open
    s_idx = np.clip(s_idx, 0, n_slots)
    e_idx = np.clip(e_idx, 0, n_slots)

    # Greedy-Intervallfärbung je Gruppe (minimale Raumzahl)
    room_ids = np.full(df.shape[0], -1, dtype=np.int32)

    order = np.lexsort((s_idx, grp_codes))  # erst Gruppe, dann Startzeit
    grp_sorted = grp_codes[order]
    s_sorted = s_idx[order]
    e_sorted = e_idx[order]

    # Gruppengrenzen in der sortierten Reihenfolge
    bounds = np.flatnonzero(np.r_[True, grp_sorted[1:] != grp_sorted[:-1], True])

    for g_start, g_end in zip(bounds[:-1], bounds[1:]):
        # Min-Heap aus (end_idx, room_id) der laufenden Meetings
        active: list[tuple[int, int]] = []
        free: list[int] = []
        next_room = 0
        for k in range(g_start, g_end):
            s, e = int(s_sorted[k]), int(e_sorted[k])
            # Räume freigeben, deren Meeting vor dem aktuellen Start endet
            while active and active[0][0] <= s:
                _, rid = heapq.heappop(active)
                heapq.heappush(free, rid)
            if free:
                rid = heapq.heappop(free)
            else:
                rid = next_room
                next_room += 1
            heapq.heappush(active, (e, rid))
            room_ids[order[k]] = rid

    df[room_col] = room_ids

    # Meetings in Slot-Zeilen expandieren (nur belegte Slots)
    lengths = (e_idx - s_idx).astype(int)
    keep = lengths > 0
    if not np.any(keep):
        cols = list(by) + [room_col, "time_idx", "time_float", "meeting_id", "busy"]
        return pd.DataFrame(columns=cols)

    df_nonzero = df.loc[keep].reset_index(drop=True)
    s_nz = s_idx[keep]
    e_nz = e_idx[keep]
    len_nz = lengths[keep]

    # Slot-Bereiche je Meeting bauen; die Python-Schleife ist hier in der Praxis
    # schnell genug.
    time_idx_blocks = [np.arange(s, e, dtype=np.int16) for s, e in zip(s_nz, e_nz)]
    time_idx = np.concatenate(time_idx_blocks)

    rep_blocks = [np.repeat(df_nonzero[k].to_numpy(), len_nz) for k in by]
    room_block = np.repeat(df_nonzero[room_col].to_numpy(), len_nz).astype(np.int32)
    mid_block = np.repeat(df_nonzero["meeting_id"].to_numpy(), len_nz).astype(np.int64)

    out = pd.DataFrame(
        {
            **{k: v for k, v in zip(by, rep_blocks)},
            room_col: room_block,
            "time_idx": time_idx,
        }
    )

    out["time_float"] = slot_times[out["time_idx"].to_numpy()].astype(np.float32)
    out["meeting_id"] = mid_block
    out["busy"] = np.ones(out.shape[0], dtype=np.int8)

    if include_idle:
        # Vollraster je (Gruppe, room_id) x Zeitslot erzeugen und dagegen joinen
        # Räume je Gruppe bestimmen
        grp_key_df = pd.DataFrame(list(grp_uniques), columns=list(by))
        grp_key_df["__grp_id__"] = np.arange(G, dtype=np.int32)
        df = df.merge(grp_key_df, left_on=list(by), right_on=list(by), how="left")
        rooms_per_grp = pd.DataFrame(
            {
                "__grp_id__": df.groupby("__grp_id__")[room_col]
                .max()
                .fillna(-1)
                .astype(int)
                .index,
                "max_room": df.groupby("__grp_id__")[room_col]
                .max()
                .fillna(-1)
                .astype(int)
                .values,
            }
        )
        # Raster aufbauen
        rows = []
        for gid, max_room in zip(
            rooms_per_grp["__grp_id__"].to_numpy(), rooms_per_grp["max_room"].to_numpy()
        ):
            if max_room < 0:
                continue
            # Werte des Gruppenschlüssels
            gvals = grp_key_df.loc[grp_key_df["__grp_id__"] == gid, list(by)].iloc[0]
            rr, tt = np.meshgrid(
                np.arange(max_room + 1, dtype=np.int32),
                np.arange(n_slots, dtype=np.int16),
                indexing="ij",
            )
            base = pd.DataFrame(
                {
                    **{k: np.repeat(gvals[k], rr.size) for k in by},
                    room_col: rr.ravel(),
                    "time_idx": tt.ravel(),
                }
            )
            rows.append(base)
        if rows:
            full_grid = pd.concat(rows, ignore_index=True)
            full_grid["time_float"] = slot_times[
                full_grid["time_idx"].to_numpy()
            ].astype(np.float32)
            occ = out.merge(
                full_grid,
                on=list(by) + [room_col, "time_idx", "time_float"],
                how="right",
            )
            occ["busy"] = occ["busy"].fillna(0).astype(np.int8)
            occ["meeting_id"] = occ["meeting_id"].fillna(-1).astype(np.int64)
            return occ.sort_values(list(by) + [room_col, "time_idx"]).reset_index(
                drop=True
            )

    return out.sort_values(list(by) + [room_col, "time_idx"]).reset_index(drop=True)


# -------------------------------------------------
# Gemeinsamer Simulationskern (von beiden run_simulation-Varianten genutzt)
# -------------------------------------------------


def _prep_dist(d: Mapping[float, float], dtype=float) -> Tuple[np.ndarray, np.ndarray]:
    """Zerlegt eine ``{Wert: Gewicht}``-Zuordnung in Werte und normierte
    Wahrscheinlichkeiten.
    """
    vals = np.array(list(d.keys()), dtype=dtype)
    probs = np.array(list(d.values()), dtype=float)
    s = probs.sum()
    probs = probs / s if s > 0 else np.ones_like(probs) / len(probs)
    return vals, probs


def _build_meeting_dists(
    meeting_size_dist: Mapping[int, float],
    meeting_duration_dist: Mapping[float, float],
    meeting_start_time_dist: Mapping[float, float],
) -> _MeetingDists:
    """Bündelt die drei Meeting-Verteilungen zu ziehbereiten Arrays."""
    size_vals, size_probs = _prep_dist(meeting_size_dist, dtype=int)
    dur_vals, dur_probs = _prep_dist(meeting_duration_dist, dtype=float)
    start_vals, start_probs = _prep_dist(meeting_start_time_dist, dtype=float)
    return _MeetingDists(
        size_vals=size_vals,
        size_probs=size_probs,
        dur_vals=dur_vals,
        dur_probs=dur_probs,
        start_vals=start_vals,
        start_probs=start_probs,
    )


def _normalize_week_weights(
    week_weighting: Optional[Mapping[int, float]], iso_weeks: np.ndarray
) -> np.ndarray:
    """Bildet eine ``{ISO-Woche: Gewicht}``-Zuordnung auf `iso_weeks` ab und normiert
    sie auf Summe 1.

    Fehlende Wochen erhalten den Basiswert 1.0; negative oder nicht endliche
    Gewichte zählen als 0. Bleibt nichts Positives übrig, wird auf Gleichverteilung
    zurückgefallen.
    """
    n_weeks = int(iso_weeks.size)
    if n_weeks == 0:
        return np.empty(0, dtype=float)

    if week_weighting is None:
        week_weights = np.ones(n_weeks, dtype=float)
    else:
        week_weights = np.array(
            [float(week_weighting.get(int(w), 1.0)) for w in iso_weeks], dtype=float
        )
        week_weights[~np.isfinite(week_weights) | (week_weights < 0)] = 0.0
        if week_weights.sum() <= 0:
            week_weights = np.ones(n_weeks, dtype=float)

    return week_weights / week_weights.sum()


MEETING_COLUMNS: Tuple[str, ...] = (
    "replication",
    "meeting_id",
    "unit",
    "date",
    "weekNumber",
    "size",
    "duration",
    "person_hours",
    "start_time",
    "end_time",
)


def _build_meetings_frame(meeting_records: List[List[object]]) -> pd.DataFrame:
    """Überführt die während eines Laufs gesammelten Meeting-Records in einen DataFrame."""
    return pd.DataFrame(meeting_records, columns=list(MEETING_COLUMNS))


def _simulate_unit(
    rng: np.random.Generator,
    *,
    replication: int,
    unit: str,
    profile: Mapping[str, object],
    start_date: date,
    end_date: date,
    iso_weeks: np.ndarray,
    week_weights: np.ndarray,
    min_bg: float,
    max_bg: float,
    step_bg: float,
    employment_rate_variability: float,
    weeks_not_working: int,
    min_cleardesk_slots: int,
    dists: _MeetingDists,
    time_to_idx: Dict[float, int],
    next_meeting_id: int,
    meeting_records: List[List[object]],
) -> Tuple[_UnitSimulation, int]:
    """Simuliert eine Organisationseinheit für eine Replikation.

    Durchläuft die gesamte Kette für eine einzelne Einheit: Beschäftigungsgrade,
    Arbeitswochen, Halbtags-Kategorien, Balancing gegen die Ziele, Erzeugung und
    Zuweisung der Meetings sowie die daraus folgende Cleardesk- und
    Einzelarbeitsplatz-Belegung. Dies ist der gemeinsame Kern von `run_simulation`
    und `run_simulation_alldata`; beide verbrauchen den Zufallsgenerator daher in
    exakt derselben Reihenfolge und erzeugen bei gleichem Seed identische Ziehungen.

    Parameters
    ----------
    rng : np.random.Generator
        Wird in place weitergedreht - Aufrufer müssen denselben Generator über alle
        Einheiten hinweg wiederverwenden.
    replication, unit : int, str
        Werden zur Nachvollziehbarkeit in die Meeting-Records geschrieben.
    profile : Mapping
        Profil der Einheit mit den Schlüsseln 'num_employees', 'employment_rate',
        'office', 'meeting' und optional 'week_factor'.
    iso_weeks, week_weights : np.ndarray
        ISO-Wochennummern des Zeitraums und ihre normierten Gewichte (siehe
        `_normalize_week_weights`).
    min_cleardesk_slots : int
        Meetinglänge (in 30-Minuten-Slots), ab der der Arbeitsplatz als geräumt gilt.
    meeting_records : list
        Wird in place ergänzt, eine Zeile je erzeugtem Meeting.

    Returns
    -------
    tuple[_UnitSimulation, int]
        Die Slot-Arrays der Einheit und die nächste freie Meeting-ID.
    """
    num_employees = int(profile["num_employees"])  # type: ignore[arg-type]
    target_rate = float(profile["employment_rate"])  # type: ignore[arg-type]
    office_share = float(profile["office"])  # type: ignore[arg-type]
    meeting_ratio_center = float(profile["meeting"])  # type: ignore[arg-type]
    week_factor = profile.get("week_factor", {})  # type: ignore[union-attr]

    # Kalender & Halbtags-Kategorien für diese Einheit
    cal, _, _, _, halfdays, halfday_probs = prepare_calendar(
        start_date, end_date, week_factor
    )

    # Beschäftigungsgrade
    bgs = draw_bgs(
        rng,
        num_employees=num_employees,
        target_rate=target_rate,
        min_bg=min_bg,
        max_bg=max_bg,
        step_bg=step_bg,
        tolerance=employment_rate_variability,
    )

    # Arbeitswochen je MA (gewichtet ohne Zurücklegen)
    week_map = sample_working_weeks_vectorized(
        rng,
        iso_weeks=iso_weeks,
        week_weights=week_weights,
        num_employees=num_employees,
        weeks_not_working=weeks_not_working,
    )
    weekmask_half = week_map[:, cal.slot_weeknums_half]

    # Halbtags-Kategorien je MA
    chosen_cat_mask = build_category_mask_vectorized(
        rng,
        num_employees=num_employees,
        bgs=bgs,
        n_cats=len(halfdays),
        halfday_probs=halfday_probs,
    )
    catmask_half = chosen_cat_mask[:, cal.slot_cat_idx_half]

    # Präsenz-Halbtage & Balancing gegen Wochen-/Kategorienziele
    present_half = catmask_half & weekmask_half
    weeks_working = max(0, len(iso_weeks) - weeks_not_working)
    total_slots_unit = int(np.sum(bgs * 10)) * weeks_working
    targets = np.rint(halfday_probs * total_slots_unit * office_share).astype(int)

    # ISO-Woche -> Positionsindex im aktuellen Zeitraum
    remap = np.full(54, -1, dtype=np.int32)
    remap[iso_weeks] = np.arange(len(iso_weeks), dtype=np.int32)
    week_idx_half = remap[cal.slot_weeknums_half]
    if np.any(week_idx_half < 0):
        # Sollte nicht passieren; defensiv auf 0 setzen
        week_idx_half = np.where(week_idx_half < 0, 0, week_idx_half)

    present_half, _metrics = adjust_presence_to_targets(
        present_half,
        week_weights=week_weights,
        total_slots_unit=total_slots_unit,
        office_share=office_share,
        rate_variability=employment_rate_variability,
        slot_weeknums_half=week_idx_half,  # 0..n_weeks-1
        slot_cat_idx_half=cal.slot_cat_idx_half,
        targets=targets,
        rng=rng,
        max_iter=10,
    )

    # Halbtage -> (E,D,S) Slotraster
    E, twoD = present_half.shape
    D = cal.n_days
    assert twoD == 2 * D
    present_slots = (
        present_half.reshape(E, D, 2)[:, :, :, None]
        .repeat(SLOTS_PER_HALFDAY, axis=3)
        .reshape(E, D, SLOTS_PER_DAY)
    ).astype(np.int8)

    meeting = np.zeros_like(present_slots, dtype=np.int8)
    meeting_id_arr = np.full_like(present_slots, -1, dtype=np.int32)

    # Meetings je Tag synthetisieren & zuweisen
    present_total_per_day = (
        present_half.sum(axis=0).reshape(D, 2).sum(axis=1).astype(int)
    )
    for day_idx, dts in enumerate(cal.work_dates):
        present_total = int(present_total_per_day[day_idx])
        if present_total == 0:
            continue
        meet_ratio = rng.triangular(
            meeting_ratio_center - 0.03,
            meeting_ratio_center,
            meeting_ratio_center + 0.07,
        )
        # 4.5h = Präsenzzeit eines Halbtags, present_total zählt Halbtage
        total_meetingtime = 4.5 * present_total * meet_ratio
        meetings = generate_meetings(
            rng,
            total_meetingtime,
            dists.size_vals,
            dists.size_probs,
            dists.dur_vals,
            dists.dur_probs,
            dists.start_vals,
            dists.start_probs,
        )
        if meetings.size == 0:
            continue

        next_meeting_id, meeting_records = _assign_meetings_numpy(
            rng,
            replication,
            present_slots,
            meeting,
            meeting_id_arr,
            time_to_idx,
            unit,
            day_idx,
            dts,
            next_meeting_id,
            meeting_records,
            meetings,
        )

    # Cleardesk: ab `min_cleardesk_slots` zusammenhängenden Meeting-Slots gilt der
    # Arbeitsplatz als geräumt und fällt aus der Einzel-AP-Nachfrage heraus.
    consec = _run_lengths_meeting_segments(meeting)
    cleardesk = ((meeting == 1) & (consec >= min_cleardesk_slots)).astype(np.int8)
    einzel_ap = (present_slots & (1 - cleardesk)).astype(np.int8)

    return (
        _UnitSimulation(
            calendar=cal,
            bgs=bgs,
            present=present_slots,
            meeting=meeting,
            meeting_id=meeting_id_arr,
            einzel_ap=einzel_ap,
            cleardesk=cleardesk,
            consec_meeting_slots=consec,
        ),
        next_meeting_id,
    )


# -------------------------------------------------
# Öffentliche API: run_simulation (erst NumPy, DataFrames ganz am Schluss)
# -------------------------------------------------


def run_simulation(
    *,
    start_date: date,
    end_date: date,
    profiles: Dict[str, Dict[str, float]],
    min_bg: float = 0.4,
    max_bg: float = 1.0,
    step_bg: float = 0.1,
    employment_rate_variability: float = 0.01,
    weeks_not_working: int = 7,
    iterations: int = 1,
    seed: int | None = 42,
    min_cleardesk_hours: float = 1.5,
    meeting_room_max_size: Optional[Mapping[str, int]] = None,
    week_weighting: Optional[Mapping[int, float]] = None,
    meeting_size_dist: Optional[Mapping[int, float]] = None,
    meeting_duration_dist: Optional[Mapping[float, float]] = None,
    meeting_start_time_dist: Optional[Mapping[float, float]] = None,
    return_slot_totals: bool = False,
) -> SimulationResult | SimulationResultWithSlots:
    """Speichersparende Simulation: aggregiert direkt je Slot statt je Mitarbeitendem.

    Parameters
    ----------
    start_date, end_date : date
        Simulationszeitraum (Wochenenden werden verworfen).
    profiles : dict
        Organisationseinheiten mit den Schlüsseln 'num_employees',
        'num_fixed_employees' (optional), 'employment_rate', 'office', 'meeting'
        und 'week_factor' (Wochentagsverteilung der Präsenz).
    min_bg, max_bg, step_bg : float
        Raster der gezogenen Beschäftigungsgrade.
    employment_rate_variability : float
        Relative Toleranz für Beschäftigungsgrad und Präsenz-Balancing.
    weeks_not_working : int
        Abwesende Wochen je Mitarbeitendem (Ferien/Absenzen).
    iterations : int
        Anzahl Replikationen.
    seed : int | None
        Seed des Zufallsgenerators; gleicher Seed -> identische Ergebnisse.
    min_cleardesk_hours : float
        Ab dieser Meetingdauer gilt der Arbeitsplatz als geräumt.
    meeting_room_max_size : Mapping[str, int] | None
        Raumklassen und ihre maximale Personenzahl, z.B. {'klein': 4, 'mittel': 8}.
    week_weighting : Mapping[int, float] | None
        Gewicht je ISO-Kalenderwoche; None = Gleichverteilung.
    meeting_size_dist, meeting_duration_dist, meeting_start_time_dist : Mapping
        Verteilungen für Teilnehmerzahl, Dauer (h) und Startzeit der Meetings.
    return_slot_totals : bool
        Zusätzlich die Slot-Summen zurückgeben (Basis der Risikokennwerte).

    Returns
    -------
    peaks_df : DataFrame
        Je (replication, weekNumber, date) der Tagespeak der benötigten
        Einzelarbeitsplätze über ALLE Einheiten ('daily_peak_einzel_ap', ohne fixe
        Arbeitsplätze).
    all_meetings : DataFrame
        Ein Datensatz je Meeting inkl. 'meeting_room_size'; Basis für die
        Meetingraum-Auswertung.
    slot_totals_df : DataFrame, nur bei ``return_slot_totals=True``
        Über alle Einheiten aggregierte Einzel-AP-Nachfrage je (replication,
        weekNumber, date, time_idx, time_float), getrennt nach 'einzel_ap'
        (Nachfrage im Sharing-Pool) und 'einzel_ap_fixed' (Präsenz-Nachfrage der
        zugewiesenen/fixen Arbeitsplätze). Grössenordnung ~ Iterationen x Tage x
        Slots/Tag, unabhängig von der Mitarbeiterzahl - für Detail je
        Mitarbeitendem siehe `run_simulation_alldata`.
    """
    rng = np.random.default_rng(seed)

    # Wochengewichte auf den Zeitraum mappen und normalisieren
    weeks = pd.date_range(start=start_date, end=end_date, freq="W-MON")
    iso_weeks = weeks.isocalendar().week.to_numpy().astype(int)
    week_weights = _normalize_week_weights(week_weighting, iso_weeks)

    dists = _build_meeting_dists(
        meeting_size_dist, meeting_duration_dist, meeting_start_time_dist
    )

    all_meeting_records: List[List[object]] = []
    next_meeting_id = 0
    min_cleardesk_slots = int(round(min_cleardesk_hours / SLOT_LEN_HOURS))
    # Zeitraster ändert sich nie zwischen Einheiten/Tagen/Iterationen -> einmal bauen
    time_to_idx = {float(t): i for i, t in enumerate(TIMES_DAY)}
    # Tagesende (17:00) als exklusives Slot-Ende, sonst fallen Meetings bis 17:00 weg
    time_to_idx[float(TIMES_DAY[-1]) + SLOT_LEN_HOURS] = len(TIMES_DAY)

    peaks_list: List[pd.DataFrame] = []
    slot_totals_list: List[pd.DataFrame] = []

    for it in range(iterations):
        # Slot-Summen über ALLE Einheiten dieser Iteration aufsummieren
        slot_totals_it: List[pd.DataFrame] = []

        for unit, profile in profiles.items():
            num_employees = int(profile["num_employees"])
            num_fixed_employees = max(
                0, min(int(profile.get("num_fixed_employees", 0)), num_employees)
            )

            sim, next_meeting_id = _simulate_unit(
                rng,
                replication=it,
                unit=unit,
                profile=profile,
                start_date=start_date,
                end_date=end_date,
                iso_weeks=iso_weeks,
                week_weights=week_weights,
                min_bg=min_bg,
                max_bg=max_bg,
                step_bg=step_bg,
                employment_rate_variability=employment_rate_variability,
                weeks_not_working=weeks_not_working,
                min_cleardesk_slots=min_cleardesk_slots,
                dists=dists,
                time_to_idx=time_to_idx,
                next_meeting_id=next_meeting_id,
                meeting_records=all_meeting_records,
            )
            cal = sim.calendar
            D = cal.n_days
            E = sim.einzel_ap.shape[0]

            # ---- AGGREGATION je Einheit: über Mitarbeitende summieren -> (D,S)
            # Mitarbeitende mit fixem Arbeitsplatz belegen keinen Sharing-Desk,
            # zählen also nicht in den Tagespeak der Einzel-APs (Meetings
            # weiterhin oben berücksichtigt).
            einzel_sum = sim.einzel_ap[: E - num_fixed_employees].sum(axis=0)  # (D,S)
            # Tatsächliche Präsenz-Nachfrage der zugewiesenen (fixen) Arbeitsplätze,
            # separat für die Risikokennwerte (dort ist Zugewiesen eigenes Angebot)
            einzel_sum_fixed = sim.einzel_ap[E - num_fixed_employees :].sum(axis=0)

            # Flach machen => je (date, time_idx) ein Zähler
            slot_idx_one_day = np.arange(SLOTS_PER_DAY, dtype=np.int16)
            df_unit = pd.DataFrame(
                {
                    "date": np.repeat(cal.work_dates.values, SLOTS_PER_DAY),
                    "weekNumber": np.repeat(
                        cal.iso_weeks_per_day.astype(np.int16), SLOTS_PER_DAY
                    ),
                    "time_idx": np.tile(slot_idx_one_day, D),
                    "time_float": np.tile(cal.times_day, D).astype(np.float32),
                    "einzel_ap": einzel_sum.reshape(-1).astype(np.int32),
                    "einzel_ap_fixed": einzel_sum_fixed.reshape(-1).astype(np.int32),
                }
            )
            slot_totals_it.append(df_unit)

        # ---- Iterations-Total über alle Einheiten: Slots addieren, Tagespeak bilden
        if slot_totals_it:
            slots_all = pd.concat(slot_totals_it, ignore_index=True)
            slots_all = slots_all.groupby(
                ["date", "weekNumber", "time_idx", "time_float"], as_index=False
            )[["einzel_ap", "einzel_ap_fixed"]].sum()
            peaks_it = (
                slots_all.groupby(["date", "weekNumber"], as_index=False)["einzel_ap"]
                .max()
                .rename(columns={"einzel_ap": "daily_peak_einzel_ap"})
            )
            peaks_it.insert(0, "replication", np.int16(it))
            peaks_list.append(peaks_it)

            if return_slot_totals:
                slots_all_it = slots_all.copy()
                slots_all_it.insert(0, "replication", np.int16(it))
                slot_totals_list.append(slots_all_it)

    # Endgültige Peaks-Tabelle
    peaks_df = (
        pd.concat(peaks_list, ignore_index=True)
        if peaks_list
        else pd.DataFrame(
            columns=["replication", "date", "weekNumber", "daily_peak_einzel_ap"]
        )
    )

    all_meetings = _build_meetings_frame(all_meeting_records)
    if not all_meetings.empty:
        # Rightsizing: alle Werte liegen auf einem groben 0.5h/Ganzzahl-Raster und
        # sind in den kleineren Dtypes exakt darstellbar - reduziert den Speicher-
        # bedarf von all_meetings deutlich, ohne einen einzigen Wert zu verändern.
        all_meetings = all_meetings.astype(
            {
                "replication": "int16",
                "meeting_id": "int32",
                "weekNumber": "int16",
                "size": "int16",
                "duration": "float32",
                "person_hours": "float32",
                "start_time": "float32",
                "end_time": "float32",
            }
        )
    if meeting_room_max_size and not all_meetings.empty:
        all_meetings["unit"] = all_meetings["unit"].astype("category")
        all_meetings["meeting_room_size"] = compute_meeting_room_size(
            all_meetings, meeting_room_max_size
        )

    if return_slot_totals:
        slot_totals_df = (
            pd.concat(slot_totals_list, ignore_index=True)
            if slot_totals_list
            else pd.DataFrame(
                columns=[
                    "replication",
                    "date",
                    "weekNumber",
                    "time_idx",
                    "time_float",
                    "einzel_ap",
                    "einzel_ap_fixed",
                ]
            )
        )
        return peaks_df, all_meetings, slot_totals_df

    return peaks_df, all_meetings


def run_simulation_alldata(
    *,
    start_date: date,
    end_date: date,
    profiles: Dict[str, Dict[str, float]],
    min_bg: float = 0.4,
    max_bg: float = 1.0,
    step_bg: float = 0.1,
    employment_rate_variability: float = 0.01,
    weeks_not_working: int = 7,
    iterations: int = 1,
    seed: int | None = 42,
    min_cleardesk_hours: float = 1.5,
    meeting_room_max_size: Optional[Mapping[str, int]] = None,
    week_weighting: Optional[Mapping[int, float]] = None,
    meeting_size_dist: Optional[Mapping[int, float]] = None,
    meeting_duration_dist: Optional[Mapping[float, float]] = None,
    meeting_start_time_dist: Optional[Mapping[float, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Vollständige Simulation mit Ausgabe auf Mitarbeitenden-Ebene.

    Gleiches Modell und - bei gleichem Seed - dieselben Ziehungen wie
    `run_simulation`, aber mit einem Datensatz je Mitarbeitendem/Tag/Zeitslot.
    Deutlich speicherintensiver (Grössenordnung Iterationen x Mitarbeitende x Tage
    x Slots) - nur verwenden, wenn das Detail je Mitarbeitendem wirklich gebraucht
    wird (z.B. für explorative Checks in Notebooks).

    Die Parameter entsprechen `run_simulation`; 'num_fixed_employees' wird hier
    nicht ausgewertet, da die Zuordnung je Mitarbeitendem ohnehin im Ergebnis steht.

    Returns
    -------
    all_data : DataFrame
        Ein Datensatz je (replication, employee_id, date, time_idx) mit den Flags
        'present', 'meeting', 'einzel_ap', 'cleardesk' sowie 'meeting_id' und
        'consec_meeting_slots'.
    all_meetings : DataFrame
        Ein Datensatz je Meeting inkl. 'meeting_room_size'.
    """
    rng = np.random.default_rng(seed)

    # Wochengewichte auf den Zeitraum mappen und normalisieren
    weeks = pd.date_range(start=start_date, end=end_date, freq="W-MON")
    iso_weeks = weeks.isocalendar().week.to_numpy().astype(int)
    week_weights = _normalize_week_weights(week_weighting, iso_weeks)

    dists = _build_meeting_dists(
        meeting_size_dist, meeting_duration_dist, meeting_start_time_dist
    )

    all_meeting_records: List[List[object]] = []
    next_meeting_id = 0
    min_cleardesk_slots = int(round(min_cleardesk_hours / SLOT_LEN_HOURS))
    time_to_idx = {float(t): i for i, t in enumerate(TIMES_DAY)}
    # Tagesende (17:00) als exklusives Slot-Ende, sonst fallen Meetings bis 17:00 weg
    time_to_idx[float(TIMES_DAY[-1]) + SLOT_LEN_HOURS] = len(TIMES_DAY)

    final_cols: Dict[str, List[np.ndarray]] = {
        "replication": [],
        "date_idx": [],
        "time_idx": [],
        "unit": [],
        "employee_id": [],
        "bg": [],
        "present": [],
        "meeting": [],
        "einzel_ap": [],
        "cleardesk": [],
        "meeting_id": [],
        "consec_meeting_slots": [],
    }

    emp_id_start_global = 0
    cal: Optional[Calendar] = None

    for it in range(iterations):
        for unit, profile in profiles.items():
            sim, next_meeting_id = _simulate_unit(
                rng,
                replication=it,
                unit=unit,
                profile=profile,
                start_date=start_date,
                end_date=end_date,
                iso_weeks=iso_weeks,
                week_weights=week_weights,
                min_bg=min_bg,
                max_bg=max_bg,
                step_bg=step_bg,
                employment_rate_variability=employment_rate_variability,
                weeks_not_working=weeks_not_working,
                min_cleardesk_slots=min_cleardesk_slots,
                dists=dists,
                time_to_idx=time_to_idx,
                next_meeting_id=next_meeting_id,
                meeting_records=all_meeting_records,
            )
            cal = sim.calendar
            num_employees, D, _ = sim.present.shape

            # Long-Format je (MA, Tag, Slot) aufbauen
            n_rows_unit = num_employees * D * SLOTS_PER_DAY
            date_idx_flat = np.tile(
                np.repeat(np.arange(D, dtype=np.int32), SLOTS_PER_DAY), num_employees
            )
            time_idx_flat = np.tile(
                np.tile(np.arange(SLOTS_PER_DAY, dtype=np.int16), D), num_employees
            )

            emp_ids = np.arange(
                emp_id_start_global + 1,
                emp_id_start_global + 1 + num_employees,
                dtype=np.int32,
            )

            final_cols["replication"].append(np.full(n_rows_unit, it, dtype=np.int16))
            final_cols["date_idx"].append(date_idx_flat)
            final_cols["time_idx"].append(time_idx_flat)
            final_cols["unit"].append(
                np.repeat(np.array(unit, dtype=object), n_rows_unit)
            )
            final_cols["employee_id"].append(np.repeat(emp_ids, D * SLOTS_PER_DAY))
            final_cols["bg"].append(
                np.repeat(sim.bgs.astype(np.float32), D * SLOTS_PER_DAY)
            )
            final_cols["present"].append(sim.present.reshape(-1).astype(np.int8))
            final_cols["meeting"].append(sim.meeting.reshape(-1).astype(np.int8))
            final_cols["einzel_ap"].append(sim.einzel_ap.reshape(-1).astype(np.int8))
            final_cols["cleardesk"].append(sim.cleardesk.reshape(-1).astype(np.int8))
            final_cols["meeting_id"].append(sim.meeting_id.reshape(-1).astype(np.int32))
            final_cols["consec_meeting_slots"].append(
                sim.consec_meeting_slots.reshape(-1).astype(np.int16)
            )

            emp_id_start_global += num_employees

    if cal is None:
        # Keine Iteration/Einheit gelaufen -> leeres, aber typkorrektes Ergebnis
        return (
            pd.DataFrame(columns=list(final_cols)),
            _build_meetings_frame(all_meeting_records),
        )

    def _cat(arrs: List[np.ndarray], dtype=None) -> np.ndarray:
        """Hängt die Spaltenblöcke der Einheiten aneinander, optional mit Typumwandlung."""
        out = np.concatenate(arrs)
        return out.astype(dtype) if dtype is not None else out

    date_idx = _cat(final_cols["date_idx"], dtype=np.int32)
    time_idx = _cat(final_cols["time_idx"], dtype=np.int16)

    all_data = pd.DataFrame(
        {
            "replication": _cat(final_cols["replication"], dtype=np.int16),
            "date": cal.work_dates[date_idx],
            "halfday": pd.Categorical(
                np.where(time_idx < SLOTS_PER_HALFDAY, "am", "pm"), ordered=False
            ),
            "weekday": pd.Categorical(
                cal.weekday_codes_per_day[date_idx], ordered=True, categories=DAY_CODES
            ),
            "weekNumber": cal.iso_weeks_per_day[date_idx].astype(np.int16),
            "unit": pd.Categorical(_cat(final_cols["unit"])),
            "employee_id": _cat(final_cols["employee_id"], dtype=np.int32),
            "bg": _cat(final_cols["bg"], dtype=np.float32),
            "present": _cat(final_cols["present"], dtype=np.int8),
            "meeting": _cat(final_cols["meeting"], dtype=np.int8),
            "einzel_ap": _cat(final_cols["einzel_ap"], dtype=np.int8),
            "time_float": cal.times_day[time_idx].astype(np.float32),
            "meeting_id": _cat(final_cols["meeting_id"], dtype=np.int32),
            "cleardesk": _cat(final_cols["cleardesk"], dtype=np.int8),
            "consec_meeting_slots": _cat(
                final_cols["consec_meeting_slots"], dtype=np.int16
            ),
        }
    )

    all_meetings = _build_meetings_frame(all_meeting_records)
    if meeting_room_max_size and not all_meetings.empty:
        all_meetings["meeting_room_size"] = compute_meeting_room_size(
            all_meetings, meeting_room_max_size
        )

    return all_data, all_meetings


# -------------------------------------------------
# Plots
# -------------------------------------------------


def _tagespeak_series(
    df: pd.DataFrame,
    cut_off_quantile: float = CUT_OFF_QUANTILE,
    num_fixed_employees: int = 0,
) -> Tuple[pd.Series, pd.Series]:
    """Liefert (daily_peaks, avg_peaks_per_rep) für Einzelarbeitsplätze.

    Fixe Arbeitsplätze sind permanent reserviert (unabhängig von Anwesenheit) und
    zählen daher zu jedem Tagespeak dazu. Die untersten `cut_off_quantile` der
    Tagespeaks je (Replikation, Woche) werden verworfen - schwach besetzte Randtage
    sollen die Dimensionierung nicht nach unten ziehen.

    Akzeptiert beide Ergebnisformate:
    - Slot-Ebene (Spalte 'time_float' vorhanden, z.B. aus `run_simulation_alldata`)
      - die Tagespeaks werden dann hier gebildet.
    - Peak-Tabelle mit der Spalte 'daily_peak_einzel_ap' aus `run_simulation`.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        Tagespeaks je (replication, weekNumber, date) und deren Mittelwert je
        (replication, weekNumber).
    """
    if "time_float" in df.columns:
        # Alt: slot-basiert → erst Tagespeaks ermitteln
        group = (
            df.groupby(["replication", "weekNumber", "date", "time_float"])["einzel_ap"]
            .sum()
            .groupby(["replication", "weekNumber", "date"])
        )
        daily_peaks = group.max()
    else:
        # Neu: bereits Peaks je (rep, week, date)
        if "daily_peak_einzel_ap" not in df.columns:
            raise ValueError(
                "Erwarte Spalte 'daily_peak_einzel_ap' im aggregierten DataFrame."
            )
        daily_peaks = df.set_index(["replication", "weekNumber", "date"])[
            "daily_peak_einzel_ap"
        ]

    daily_peaks = daily_peaks + num_fixed_employees

    # Untere Quantile abschneiden
    daily_peaks = daily_peaks.groupby(["replication", "weekNumber"]).apply(
        lambda s: s[s >= s.quantile(cut_off_quantile)]
    )

    avg_peaks_per_rep = daily_peaks.groupby(
        ["replication", "weekNumber"]
    ).mean()  # Durchschnittlicher Tagespeak je Replication

    return daily_peaks, avg_peaks_per_rep


def compute_tagespeak_stats(
    df: pd.DataFrame,
    cut_off_quantile: float = CUT_OFF_QUANTILE,
    num_fixed_employees: int = 0,
) -> dict:
    """Kennzahlen für Einzelarbeitsplätze, ohne Plot.

    Parameters
    ----------
    df : DataFrame
        Peak-Tabelle aus `run_simulation` oder Slot-Daten aus
        `run_simulation_alldata` (siehe `_tagespeak_series`).
    cut_off_quantile : float
        Anteil der niedrigsten Tagespeaks je Woche, der verworfen wird.
    num_fixed_employees : int
        Fest zugewiesene Arbeitsplätze, die zu jedem Tagespeak addiert werden.

    Returns
    -------
    dict
        - ``max_daily_peak``: absoluter Jahrespeak (höchster Tagespeak über alle
          Replikationen)
        - ``max_avg_peak``: höchster replikationsweiter Durchschnitts-Tagespeak
        - ``mean_avg_peak``: Median der durchschnittlichen Tagespeaks
    """
    daily_peaks, avg_peaks_per_rep = _tagespeak_series(
        df, cut_off_quantile=cut_off_quantile, num_fixed_employees=num_fixed_employees
    )
    return {
        "max_daily_peak": float(daily_peaks.max()),
        "max_avg_peak": float(avg_peaks_per_rep.max()),
        "mean_avg_peak": float(avg_peaks_per_rep.median()),
    }


def select_bemessungslauf(
    df: pd.DataFrame,
    cut_off_quantile: float = CUT_OFF_QUANTILE,
    num_fixed_employees: int = 0,
) -> int:
    """Nummer der Replikation, auf der die Dimensionierung beruht ("Bemessungslauf").

    Gewählt wird die Replikation, in der der höchste durchschnittliche Tagespeak
    auftritt - also genau der Lauf, aus dem `compute_tagespeak_stats` den Wert
    ``max_avg_peak`` bezieht. Empfehlung (`compute_ap_empfehlung`) und
    Risikokennwerte rechnen auf derselben Replikation, damit die angezeigten
    Kennwerte zur ausgewiesenen Empfehlung passen.

    Parameters
    ----------
    df : DataFrame
        Peak-Tabelle aus `run_simulation` oder Slot-Daten aus
        `run_simulation_alldata` (siehe `_tagespeak_series`).
    cut_off_quantile : float
        Anteil der niedrigsten Tagespeaks je Woche, der verworfen wird.
    num_fixed_employees : int
        Fest zugewiesene Arbeitsplätze, die zu jedem Tagespeak addiert werden.

    Returns
    -------
    int
        Replikationsnummer; 0 bei leerer Eingabe.
    """
    _, avg_peaks_per_rep = _tagespeak_series(
        df, cut_off_quantile=cut_off_quantile, num_fixed_employees=num_fixed_employees
    )
    if avg_peaks_per_rep.empty:
        return 0
    idx = avg_peaks_per_rep.idxmax()
    return int(idx[0]) if isinstance(idx, tuple) else int(idx)


def plot_tagespeak(
    df: pd.DataFrame,
    cut_off_quantile: float = CUT_OFF_QUANTILE,
    num_fixed_employees: int = 0,
):
    """Balkendiagramm der Einzel-AP-Tagespeaks je Abdeckungsquantil (5%..100%).

    Jeder Balken beantwortet: wie viele Einzelarbeitsplätze decken den
    durchschnittlichen Tagespeak in X% der Simulationsdurchläufe ab? Zusätzlich
    Referenzlinien für den maximalen, den maximalen durchschnittlichen und den
    medianen durchschnittlichen Tagespeak.

    Siehe `compute_tagespeak_stats` für die reinen Kennzahlen ohne Plot.

    Returns
    -------
    matplotlib.figure.Figure
    """
    daily_peaks, avg_peaks_per_rep = _tagespeak_series(
        df, cut_off_quantile=cut_off_quantile, num_fixed_employees=num_fixed_employees
    )

    # 3. Quantile (100% .. 5%)
    quantile_levels = np.arange(0.0, 1.0, 0.05) + 0.05
    quantiles = np.quantile(avg_peaks_per_rep, q=quantile_levels)

    # 4. Zusatzlinien
    max_daily_peak = daily_peaks.max()
    max_avg_peak = avg_peaks_per_rep.max()
    mean_avg_peak = avg_peaks_per_rep.median()

    # 5. Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        [f"{int(round(q * 100, 0))}%" for q in quantile_levels],
        quantiles,
        color=["green" if q in (0.85, 0.5) else "#2a5783" for q in quantile_levels],
    )

    for bar, val in zip(bars, quantiles):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 3,
            f"{int(val)}",
            ha="center",
            va="bottom",
        )

    ax.axhline(
        max_daily_peak, color="#fa7f05", linewidth=2, label="Maximaler Tagespeak"
    )
    ax.axhline(
        max_avg_peak,
        color="#1d5706",
        linewidth=2,
        label="Max. durchschnittlicher Tagespeak",
    )
    ax.axhline(
        mean_avg_peak,
        color="#ACE60D",
        linewidth=2,
        label="Median durchschnittlicher Tagespeak",
    )

    ax.set_ylabel("Anzahl benötigter Einzel-APs")
    ax.set_xlabel("Abdeckungsgrad der Simulationen")
    ax.set_title(
        "Anzahl der benötigten Einzelarbeitsplätze für ein Büro,\n"
        "die in X% der Simulationsdurchläufe den durchschnittlichen Tagespeak abdecken"
    )
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def _meetingroom_series(
    all_meetings: pd.DataFrame, size: str
) -> Tuple[pd.Series, pd.Series]:
    """Liefert (daily_peaks, avg_peaks_per_rep) der benötigten Meetingräume.

    Ermittelt für eine Grössenklasse (`size`) direkt aus den Meeting-Rohdaten via
    `compute_required_rooms` (vektorisierter Line-Sweep) die maximale Anzahl
    gleichzeitiger Meetings je Tag. Das Ergebnis entspricht exakt dem, was eine
    Slot-für-Slot-Belegungstabelle liefern würde - ohne diese (sehr grosse)
    Zwischentabelle je zu materialisieren.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        Tagespeaks je (replication, weekNumber, date) und deren Mittelwert je
        (replication, weekNumber); beide leer, wenn es keine Meetings dieser
        Grössenklasse gibt.
    """
    if all_meetings.empty:
        empty = pd.Series(dtype=float)
        return empty, empty

    required = compute_required_rooms(
        all_meetings,
        slot_times=TIMES_DAY,
        by=("replication", "weekNumber", "date", "meeting_room_size"),
    )
    sub = required[required["meeting_room_size"] == size]
    if sub.empty:
        empty = pd.Series(dtype=float)
        return empty, empty

    daily_peaks = sub.set_index(["replication", "weekNumber", "date"])["required_rooms"]
    avg_peaks_per_rep = daily_peaks.groupby(
        ["replication", "weekNumber"]
    ).mean()  # Durchschnittlicher Tagespeak je Replication

    return daily_peaks, avg_peaks_per_rep


def compute_meetingroom_stats(all_meetings: pd.DataFrame, size: str) -> dict:
    """Kennzahlen für Meetingräume einer Grössenklasse, ohne Plot.

    Parameters
    ----------
    all_meetings : DataFrame
        Meetings inkl. der Spalte 'meeting_room_size'.
    size : str
        Grössenklasse, z.B. 'klein', 'mittel' oder 'gross'.

    Returns
    -------
    dict
        - ``max_daily_peak``: maximaler Tagespeak
        - ``max_avg_peak``: maximaler durchschnittlicher Tagespeak
        - ``mean_avg_peak``: Median der durchschnittlichen Tagespeaks (wie bei
          den Einzelarbeitsplätzen)

        Alle Werte 0.0, wenn keine Meetings dieser Klasse existieren.
    """
    daily_peaks, avg_peaks_per_rep = _meetingroom_series(all_meetings, size)
    if daily_peaks.empty:
        return {"max_daily_peak": 0.0, "max_avg_peak": 0.0, "mean_avg_peak": 0.0}
    return {
        "max_daily_peak": float(daily_peaks.max()),
        "max_avg_peak": float(avg_peaks_per_rep.max()),
        "mean_avg_peak": float(avg_peaks_per_rep.median()),
    }


def _filter_replication(
    slot_totals_df: pd.DataFrame, replication: Optional[int]
) -> pd.DataFrame:
    """Schränkt die Slot-Summen auf eine Replikation ein (``None`` = alle)."""
    if replication is None:
        return slot_totals_df
    return slot_totals_df.loc[slot_totals_df["replication"] == replication]


def _quantil_wert(werte: np.ndarray, quantile: float) -> float:
    """Kleinster Wert, den mindestens `quantile` der Läufe einhalten.

    Bewusst ohne Interpolation: der Rückgabewert ist immer ein tatsächlich
    aufgetretener Lauf-Wert, und ``_quantil_wert(x, q) <= grenze`` ist exakt
    gleichbedeutend mit "mindestens `quantile` der Läufe bleiben innerhalb der
    Grenze". Genau diese Gleichwertigkeit macht die Suche in
    `compute_ap_empfehlung` gültig.
    """
    werte = np.asarray(werte, dtype=float)
    if werte.size == 0:
        return 0.0
    k = min(max(int(np.ceil(quantile * werte.size)), 1), werte.size)
    return float(np.sort(werte)[k - 1])


def _aggregate_days(werte, quantile: Optional[float]) -> float:
    """Fasst Tageszahlen je Lauf zusammen: Mittel (``None``) oder Quantil."""
    werte = np.asarray(werte, dtype=float)
    if werte.size == 0:
        return 0.0
    if quantile is None:
        return float(werte.mean())
    return _quantil_wert(werte, quantile)


def _daily_ap_shortfall_shares(
    slot_totals_df: pd.DataFrame,
    shared_ap: float,
    zugewiesen_ap: float,
    arbeitsmoeglichkeiten: float,
    replication: Optional[int] = None,
) -> pd.DataFrame:
    """Anteil ungedeckter Standard-AP-Bedarfsstunden je Tag.

    Pro (replication, weekNumber, date) wird der Anteil der
    Einzel-AP-Bedarfsstunden (Sharing-Pool + anwesende Personen mit zugewiesenem
    Platz) ermittelt, der keinen Standard-AP findet - aufgeteilt in "noch durch
    eine Arbeitsmöglichkeit gedeckt" und "auch das nicht" (nur noch Sekundär-AP
    verfügbar). Zugewiesene Plätze sind reserviert: Engpässe entstehen nur im
    Sharing-Pool, wenn der geteilte Bedarf `shared_ap` übersteigt.

    Returns
    -------
    DataFrame
        Je Tag: 'ph_bedarf', 'ph_mit_arbeitsmoeglichkeit', 'ph_mit_sekundaer'
        (Personenstunden) sowie die Anteile 'share_arbeitsmoeglichkeit' und
        'share_sekundaer'.
    """
    slot_totals_df = _filter_replication(slot_totals_df, replication)
    demand_shared = slot_totals_df["einzel_ap"].to_numpy(dtype=float)
    demand_fixed = slot_totals_df["einzel_ap_fixed"].to_numpy(dtype=float)
    demand = demand_shared + demand_fixed
    # Zugewiesene Plätze sind reserviert: auch leer stehen sie dem Sharing-Pool
    # nicht zur Verfügung. Ausweichen muss nur, wer keinen geteilten Platz findet.
    shortfall_standard = np.clip(demand_shared - shared_ap, 0.0, None)
    covered_arbeitsmoeglichkeit = np.minimum(shortfall_standard, arbeitsmoeglichkeiten)
    shortfall_sekundaer = np.clip(shortfall_standard - arbeitsmoeglichkeiten, 0.0, None)

    df = slot_totals_df[["replication", "weekNumber", "date"]].copy()
    df["ph_bedarf"] = demand * SLOT_LEN_HOURS
    df["ph_mit_arbeitsmoeglichkeit"] = covered_arbeitsmoeglichkeit * SLOT_LEN_HOURS
    df["ph_mit_sekundaer"] = shortfall_sekundaer * SLOT_LEN_HOURS

    daily = df.groupby(["replication", "weekNumber", "date"], as_index=False)[
        ["ph_bedarf", "ph_mit_arbeitsmoeglichkeit", "ph_mit_sekundaer"]
    ].sum()
    daily["share_arbeitsmoeglichkeit"] = np.where(
        daily["ph_bedarf"] > 0,
        daily["ph_mit_arbeitsmoeglichkeit"] / daily["ph_bedarf"],
        0.0,
    )
    daily["share_sekundaer"] = np.where(
        daily["ph_bedarf"] > 0,
        daily["ph_mit_sekundaer"] / daily["ph_bedarf"],
        0.0,
    )
    return daily


def _days_over_threshold_je_lauf(
    daily: pd.DataFrame, share_col: str, threshold: float
) -> np.ndarray:
    """Anzahl Tage je Lauf, an denen `share_col` > `threshold` liegt.

    Läufe ohne einen einzigen solchen Tag gehen mit 0 ein; gezählt wird über alle
    in `daily` enthaltenen Replikationen - auch wenn das (wie beim Bemessungslauf)
    eine einzelne mit beliebiger Nummer ist.
    """
    reps = daily["replication"].unique()
    if len(reps) == 0:
        return np.zeros(0)
    flagged = daily.loc[daily[share_col] > threshold].groupby("replication").size()
    return flagged.reindex(reps, fill_value=0).to_numpy(dtype=float)


def compute_reserve_am_jahrespeak(
    absoluter_jahrespeak: float,
    shared_ap: float,
    zugewiesen_ap: float,
    arbeitsmoeglichkeiten: float,
    sekundaer_ap: float,
) -> float:
    """Reserve am Jahrespeak - verbleibende freie Einzel-APs beim absoluten Jahrespeak.

    Alle Einzelarbeitsplätze (Standard = Shared + Zugewiesen, plus
    Arbeitsmöglichkeiten und Sekundärarbeitsplätze) abzüglich des absoluten
    Belegungs-Jahrespeaks aus der Simulation.

    Returns
    -------
    float
        Positiv = Reserve, negativ = Überlastung.
    """
    total_available = shared_ap + zugewiesen_ap + arbeitsmoeglichkeiten + sekundaer_ap
    return float(total_available - absoluter_jahrespeak)


def compute_tage_ohne_standard_mit_arbeitsmoeglichkeit(
    slot_totals_df: pd.DataFrame,
    shared_ap: float,
    zugewiesen_ap: float,
    arbeitsmoeglichkeiten: float,
    threshold: float = 0.02,
    replication: Optional[int] = None,
    quantile: Optional[float] = None,
) -> float:
    """Risikokennwert 1 - Tage ohne Standard-AP, aber mit Arbeitsmöglichkeit.

    Anzahl Tage pro Jahr mit nennenswerter Einschränkung, d.h. an denen mehr als
    `threshold` (Standard 2%) der Standard-AP-Bedarfsstunden dieses Tages
    (Sharing-Pool + Zugewiesen) keinen Standardarbeitsplatz, aber noch eine
    Arbeitsmöglichkeit zur Verfügung haben.

    Parameters
    ----------
    slot_totals_df : DataFrame
        Slot-Summen aus ``run_simulation(..., return_slot_totals=True)``.
    shared_ap, zugewiesen_ap, arbeitsmoeglichkeiten : float
        Geplantes Angebot je Arbeitsplatztyp.
    threshold : float
        Anteil der Tagesbedarfsstunden, ab dem ein Tag als eingeschränkt gilt.
    replication : int | None
        Nur diese Replikation auswerten (z.B. der Bemessungslauf aus
        `select_bemessungslauf`) - das Ergebnis ist dann die Tageszahl dieses
        einen Laufs.
    quantile : float | None
        Statt des Mittels über die Läufe die Tageszahl, die mindestens dieser
        Anteil der Läufe einhält (z.B. 0.9). ``None`` mittelt wie bisher.
    """
    if slot_totals_df.empty:
        return 0.0
    daily = _daily_ap_shortfall_shares(
        slot_totals_df, shared_ap, zugewiesen_ap, arbeitsmoeglichkeiten, replication
    )
    return _aggregate_days(
        _days_over_threshold_je_lauf(daily, "share_arbeitsmoeglichkeit", threshold),
        quantile,
    )


def compute_tage_ohne_standard_und_arbeitsmoeglichkeit(
    slot_totals_df: pd.DataFrame,
    shared_ap: float,
    zugewiesen_ap: float,
    arbeitsmoeglichkeiten: float,
    threshold: float = 0.02,
    replication: Optional[int] = None,
    quantile: Optional[float] = None,
) -> float:
    """Risikokennwert 2 - Tage ohne Alternative zum Sekundärarbeitsplatz.

    Anzahl Tage pro Jahr mit nennenswerter Einschränkung, d.h. an denen mehr als
    `threshold` (Standard 2%) der Standard-AP-Bedarfsstunden dieses Tages weder
    einen Standardarbeitsplatz noch eine Arbeitsmöglichkeit, sondern nur noch
    einen Sekundärarbeitsplatz zur Verfügung haben.

    Parameter wie in `compute_tage_ohne_standard_mit_arbeitsmoeglichkeit`.
    """
    if slot_totals_df.empty:
        return 0.0
    daily = _daily_ap_shortfall_shares(
        slot_totals_df, shared_ap, zugewiesen_ap, arbeitsmoeglichkeiten, replication
    )
    return _aggregate_days(
        _days_over_threshold_je_lauf(daily, "share_sekundaer", threshold), quantile
    )


# -------------------------------------------------
# Empfehlung: minimale Anzahl Arbeitsplätze
# -------------------------------------------------


@dataclass
class _DemandGrid:
    """Slot-Bedarf mit Tages- und Laufindex - Rechenbasis der Empfehlung.

    Attributes
    ----------
    demand : np.ndarray
        Bedarf an Standard-APs je Slot: Sharing-Pool plus alle zugewiesenen
        Plätze (reserviert, auch wenn die Person fehlt).
    day_codes : np.ndarray
        Laufende Tagesnummer je Slot, passend zu `demand`.
    n_days : int
        Anzahl Tage (über alle enthaltenen Replikationen).
    bedarf_h : np.ndarray
        Bedarfs-Personenstunden je Tag.
    rep_of_day : np.ndarray
        Laufnummer (0..n_reps-1) je Tag - trennt die Tageszahlen nach Lauf.
    n_reps : int
        Anzahl enthaltener Replikationen.
    """

    demand: np.ndarray
    day_codes: np.ndarray
    n_days: int
    bedarf_h: np.ndarray
    rep_of_day: np.ndarray
    n_reps: int


def _demand_grid(
    slot_totals_df: pd.DataFrame,
    replication: Optional[int] = None,
    zugewiesen_ap: float = 0.0,
) -> _DemandGrid:
    """Baut das `_DemandGrid` aus den Slot-Summen.

    Einmal gebaut, kostet jede Auswertung eines Angebots nur noch zwei
    `np.bincount` - die Suche nach der minimalen Platzzahl kann daher viele
    Kandidaten durchprobieren, ohne die Slot-Tabelle erneut zu gruppieren.
    """
    df = _filter_replication(slot_totals_df, replication)
    demand_shared = df["einzel_ap"].to_numpy(dtype=float)
    # Bedarf an Standard-APs bei reservierten zugewiesenen Plätzen: geteilter
    # Bedarf plus alle zugewiesenen Plätze, ob besetzt oder nicht (wie im Tagespeak).
    demand = demand_shared + float(zugewiesen_ap)
    bedarf = demand_shared + df["einzel_ap_fixed"].to_numpy(dtype=float)
    if demand.size == 0:
        return _DemandGrid(
            demand, np.zeros(0, dtype=int), 0, np.zeros(0), np.zeros(0, dtype=int), 1
        )
    day_codes = df.groupby(["replication", "date"], sort=False).ngroup().to_numpy()
    n_days = int(day_codes.max()) + 1
    bedarf_h = np.bincount(day_codes, weights=bedarf * SLOT_LEN_HOURS, minlength=n_days)
    # Alle Slots eines Tages gehören zum selben Lauf - eine Zuweisung je Slot
    # genügt, um je Tag die Laufnummer zu kennen.
    rep_codes, reps = pd.factorize(df["replication"])
    rep_of_day = np.zeros(n_days, dtype=int)
    rep_of_day[day_codes] = rep_codes
    return _DemandGrid(demand, day_codes, n_days, bedarf_h, rep_of_day, len(reps))


def _days_over_je_lauf(
    grid: _DemandGrid, hours_per_slot: np.ndarray, threshold: float
) -> np.ndarray:
    """Tage je Lauf, an denen `hours_per_slot` mehr als `threshold` des Bedarfs ausmacht."""
    per_day = np.bincount(grid.day_codes, weights=hours_per_slot, minlength=grid.n_days)
    share = np.divide(
        per_day, grid.bedarf_h, out=np.zeros_like(per_day), where=grid.bedarf_h > 0
    )
    return np.bincount(
        grid.rep_of_day[share > threshold], minlength=grid.n_reps
    ).astype(float)


def _tage_ohne_standard_je_lauf(
    grid: _DemandGrid,
    standard_ap: float,
    arbeitsmoeglichkeiten: float,
    threshold: float,
) -> np.ndarray:
    """Risikokennwert 1 je Lauf auf dem `_DemandGrid`.

    Fällt in `standard_ap`, steigt aber in `arbeitsmoeglichkeiten`: zusätzliche
    Arbeitsmöglichkeiten fangen Stunden auf, die sonst auf einen Sekundär-AP
    ausweichen müssten - und zählen dann hier.
    """
    shortfall = np.clip(grid.demand - standard_ap, 0.0, None)
    covered = np.minimum(shortfall, arbeitsmoeglichkeiten)
    return _days_over_je_lauf(grid, covered * SLOT_LEN_HOURS, threshold)


def _tage_ohne_alternative_je_lauf(
    grid: _DemandGrid, gesamt_ap: float, threshold: float
) -> np.ndarray:
    """Risikokennwert 2 je Lauf auf dem `_DemandGrid`.

    Hängt nur von der Summe aus Standard-APs und Arbeitsmöglichkeiten ab und
    fällt monoton in dieser Summe.
    """
    rest = np.clip(grid.demand - gesamt_ap, 0.0, None)
    return _days_over_je_lauf(grid, rest * SLOT_LEN_HOURS, threshold)


def _smallest_supply(predicate, upper: int) -> int:
    """Kleinstes ganzzahliges Angebot in [0, `upper`], das `predicate` erfüllt.

    `predicate` muss monoton sein (einmal erfüllt, bleibt es erfüllt) und bei
    `upper` zutreffen; sonst wird `upper` zurückgegeben.
    """
    lo, hi = 0, max(upper, 0)
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def compute_ap_empfehlung(
    slot_totals_df: pd.DataFrame,
    *,
    zugewiesen_ap: int = 0,
    replication: Optional[int] = None,
    quantile: Optional[float] = 0.9,
    threshold: float = 0.02,
    max_tage_ohne_standard: float = 2.0,
    max_tage_ohne_alternative: float = 0.0,
    absoluter_jahrespeak: Optional[float] = None,
    sensitivity_range: int = 2,
) -> dict:
    """Kleinste Anzahl Standard-APs und Arbeitsmöglichkeiten, die beide Vorgaben hält.

    Gesucht ist das minimale Angebot, bei dem Risikokennwert 1 höchstens
    `max_tage_ohne_standard` Tage und Risikokennwert 2 höchstens
    `max_tage_ohne_alternative` Tage erreicht - vorrangig minimiert wird die Zahl
    der Standard-APs.

    Zwei Bemessungsgrundlagen stehen zur Wahl:

    - **Quantil über alle Läufe** (Standard, ``quantile=0.9``): Die Vorgaben
      müssen in mindestens diesem Anteil der Replikationen eingehalten sein. Das
      Ergebnis hängt nicht davon ab, welcher einzelne Lauf zufällig auffällt, und
      wird mit mehr Iterationen stabiler.
    - **Einzelner Lauf** (``replication=...``, dann ``quantile=None``): rechnet
      nur auf dieser Replikation, z.B. dem Bemessungslauf aus
      `select_bemessungslauf`. Achtung: der Lauf mit dem höchsten Ø-Tagespeak ist
      nicht zwingend der mit dem höchsten Platzbedarf - eine einzelne
      Spitzenwoche macht noch kein anspruchsvolles Jahr.

    Das Verfahren nutzt zwei Eigenschaften der Kennwerte (siehe
    `_daily_ap_shortfall_shares`):

    1. Risikokennwert 2 hängt nur von der **Summe** ``standard_ap +
       arbeitsmoeglichkeiten`` ab und fällt monoton darin. Die kleinste zulässige
       Summe ``gesamt_ap`` lässt sich daher direkt per Binärsuche bestimmen.
    2. Zu jedem ``standard_ap`` ist ``arbeitsmoeglichkeiten = gesamt_ap -
       standard_ap`` optimal: weniger verletzt Kennwert 2, mehr verschlechtert
       Kennwert 1. Entlang dieser Geraden fällt Kennwert 1 monoton in
       ``standard_ap``, also genügt eine zweite Binärsuche.

    Beides bleibt im Quantil-Modus gültig: `_quantil_wert` ist ohne Interpolation
    definiert, damit "Quantil <= Grenze" gleichbedeutend ist mit "mindestens
    `quantile` der Läufe halten die Grenze ein" - und diese Bedingung erbt die
    Monotonie der einzelnen Läufe.

    Eine Lösung existiert immer: bei ``standard_ap = gesamt_ap`` ist
    ``arbeitsmoeglichkeiten = 0`` und Risikokennwert 1 damit 0.

    Parameters
    ----------
    slot_totals_df : DataFrame
        Slot-Summen aus ``run_simulation(..., return_slot_totals=True)``.
    zugewiesen_ap : int
        Fest zugewiesene Arbeitsplätze. Sie sind durch die Profile vorgegeben und
        keine freie Grösse; minimiert wird nur der Sharing-Pool (`shared_ap`).
    replication : int | None
        Auf diese eine Replikation einschränken. Nur zusammen mit
        ``quantile=None`` sinnvoll.
    quantile : float | None
        Anteil der Läufe, der die Vorgaben einhalten muss. ``None`` mittelt über
        die enthaltenen Läufe.
    threshold : float
        Anteil der Tagesbedarfsstunden, ab dem ein Tag als eingeschränkt gilt.
    max_tage_ohne_standard, max_tage_ohne_alternative : float
        Zulässige Tageszahl für Risikokennwert 1 bzw. 2.
    absoluter_jahrespeak : float | None
        Peak, den die Sekundärarbeitsplätze noch auffangen sollen - z.B. der
        ``max_daily_peak`` aus `compute_tagespeak_stats`, damit
        `compute_reserve_am_jahrespeak` nicht negativ wird. ``None`` nimmt den
        Spitzenbedarf der ausgewerteten Läufe.
    sensitivity_range : int
        Wie viele Plätze ober- und unterhalb der Empfehlung die Sensitivitäts-
        tabelle zeigt.

    Returns
    -------
    dict
        ``shared_ap``, ``zugewiesen_ap``, ``standard_ap``,
        ``arbeitsmoeglichkeiten``, ``gesamt_ap``, ``sekundaer_ap``, die beiden
        erreichten Kennwerte (``tage_ohne_standard``, ``tage_ohne_alternative``),
        die Bemessungsgrundlage (``replication``, ``quantile``, ``n_laeufe``)
        sowie ``sensitivity`` - je eine Zeile pro Variante der Standard-AP-Zahl
        bei unveränderten Arbeitsmöglichkeiten.
    """
    zugewiesen_ap = int(zugewiesen_ap)
    grid = _demand_grid(slot_totals_df, replication, zugewiesen_ap)
    basis = {"replication": replication, "quantile": quantile, "n_laeufe": grid.n_reps}
    if grid.n_days == 0:
        return {
            **basis,
            "shared_ap": 0,
            "zugewiesen_ap": zugewiesen_ap,
            "standard_ap": zugewiesen_ap,
            "arbeitsmoeglichkeiten": 0,
            "gesamt_ap": zugewiesen_ap,
            "sekundaer_ap": 0,
            "tage_ohne_standard": 0.0,
            "tage_ohne_alternative": 0.0,
            "sensitivity": [],
        }

    def rk1(standard_ap: float, arbeitsmoeglichkeiten: float) -> float:
        return _aggregate_days(
            _tage_ohne_standard_je_lauf(
                grid, standard_ap, arbeitsmoeglichkeiten, threshold
            ),
            quantile,
        )

    def rk2(gesamt_ap: float) -> float:
        return _aggregate_days(
            _tage_ohne_alternative_je_lauf(grid, gesamt_ap, threshold), quantile
        )

    upper = int(np.ceil(grid.demand.max()))

    # 1) Kleinste Gesamtzahl (Standard + Arbeitsmöglichkeiten) für Kennwert 2
    gesamt_ap = _smallest_supply(lambda t: rk2(t) <= max_tage_ohne_alternative, upper)

    # 2) Davon so wenig wie möglich als Standard-AP, ohne Kennwert 1 zu reissen
    standard_ap = _smallest_supply(
        lambda s: rk1(s, gesamt_ap - s) <= max_tage_ohne_standard, gesamt_ap
    )
    # Zugewiesene Plätze sind gesetzt und können nicht unterschritten werden
    standard_ap = max(standard_ap, zugewiesen_ap)
    arbeitsmoeglichkeiten = max(gesamt_ap - standard_ap, 0)

    peak = (
        float(grid.demand.max())
        if absoluter_jahrespeak is None
        else float(absoluter_jahrespeak)
    )
    sekundaer_ap = max(int(np.ceil(peak)) - standard_ap - arbeitsmoeglichkeiten, 0)

    sensitivity = []
    for delta in range(-sensitivity_range, sensitivity_range + 1):
        variante = standard_ap + delta
        if variante < zugewiesen_ap:
            continue
        sensitivity.append(
            {
                "standard_ap": variante,
                "shared_ap": variante - zugewiesen_ap,
                "arbeitsmoeglichkeiten": arbeitsmoeglichkeiten,
                "tage_ohne_standard": rk1(variante, arbeitsmoeglichkeiten),
                "tage_ohne_alternative": rk2(variante + arbeitsmoeglichkeiten),
                "empfehlung": delta == 0,
            }
        )

    return {
        **basis,
        "shared_ap": standard_ap - zugewiesen_ap,
        "zugewiesen_ap": zugewiesen_ap,
        "standard_ap": standard_ap,
        "arbeitsmoeglichkeiten": arbeitsmoeglichkeiten,
        "gesamt_ap": standard_ap + arbeitsmoeglichkeiten,
        "sekundaer_ap": sekundaer_ap,
        "tage_ohne_standard": rk1(standard_ap, arbeitsmoeglichkeiten),
        "tage_ohne_alternative": rk2(standard_ap + arbeitsmoeglichkeiten),
        "sensitivity": sensitivity,
    }


def plot_meetingrooms(all_meetings: pd.DataFrame, size: str):
    """Balkendiagramm der benötigten Meetingräume einer Grössenklasse.

    Aufbau analog zu `plot_tagespeak`: benötigte Räume je Abdeckungsquantil, mit
    Referenzlinien für den maximalen, den maximalen durchschnittlichen und den
    mittleren durchschnittlichen Tagespeak.

    Returns
    -------
    matplotlib.figure.Figure | None
        None, wenn es keine Meetings dieser Grössenklasse gibt.
    """
    daily_peaks, avg_peaks_per_rep = _meetingroom_series(all_meetings, size)
    if daily_peaks.empty:
        print(f"Keine Daten für {size} Meetingräume.")
        return

    # 3. Quantile (100% .. 5%) runden auf 2 stellige Zahl
    quantile_levels = np.arange(0.0, 1.0, 0.05) + 0.05
    quantiles = np.quantile(avg_peaks_per_rep, q=quantile_levels)

    # 4. Zusatzlinien
    max_daily_peak = daily_peaks.max()
    max_avg_peak = avg_peaks_per_rep.max()
    mean_avg_peak = avg_peaks_per_rep.median()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        [f"{int(round(q * 100, 0))}%" for q in quantile_levels],
        quantiles,
        color=["green" if q in (0.85, 0.5) else "#2a5783" for q in quantile_levels],
    )
    for bar, val in zip(bars, quantiles):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{int(val)}",
            ha="center",
            va="bottom",
        )

    ax.axhline(
        max_daily_peak, color="#fa7f05", linewidth=2, label="Maximaler Tagespeak"
    )
    ax.axhline(
        max_avg_peak,
        color="#1d5706",
        linewidth=2,
        label="Max. durchschnittlicher Tagespeak",
    )
    ax.axhline(
        mean_avg_peak,
        color="#ACE60D",
        linewidth=2,
        label="Median durchschnittlicher Tagespeak",
    )

    ax.set_ylabel(f"Anzahl benötigter {size}-Meetingräume")
    ax.set_xlabel("Abdeckungsgrad der Simulationen")
    ax.set_title(
        f"Anzahl der benötigten {size}-Meetingräume für ein Büro,\n"
        f"die in X% der Simulationsdurchläufe den durchschnittlichen Tagespeak abdecken"
    )
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


# -------------------------------------------------
# Beispielverwendung
# -------------------------------------------------

#: Relative Präsenz je Wochentag (Mo-Fr), Basis der Halbtags-Kategorien.
DEMO_WEEK_FACTOR = {"mon": 0.175, "tue": 0.245, "wed": 0.23, "thu": 0.23, "fri": 0.12}

#: Relatives Gewicht je ISO-Kalenderwoche (Ferien-/Saisoneffekte).
DEMO_WEEK_SCALE = {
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

#: Beispielhafte Organisationseinheiten.
DEMO_PROFILES = {
    "Abteilung_A": {
        "num_employees": 40,
        "num_fixed_employees": 8,
        "employment_rate": 0.8,
        "office": 0.7,
        "meeting": 0.3,
        "not_office": 0.3,
        "week_factor": DEMO_WEEK_FACTOR,
    },
    "Team_B": {
        "num_employees": 30,
        "num_fixed_employees": 6,
        "employment_rate": 0.75,
        "office": 0.6,
        "meeting": 0.25,
        "not_office": 0.4,
        "week_factor": DEMO_WEEK_FACTOR,
    },
    "Funktion_C": {
        "num_employees": 30,
        "num_fixed_employees": 10,
        "employment_rate": 0.85,
        "office": 0.8,
        "meeting": 0.4,
        "not_office": 0.2,
        "week_factor": DEMO_WEEK_FACTOR,
    },
}

#: Verteilung der Teilnehmerzahl je Meeting.
DEMO_MEETING_SIZE_DIST = {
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
DEMO_MEETING_DURATION_DIST = {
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
DEMO_MEETING_START_TIME_DIST = {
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
DEMO_MEETING_ROOM_MAX_SIZE = {"klein": 4, "mittel": 10, "gross": 20}


def build_demo_week_weighting(start: date, end: date) -> Dict[int, float]:
    """Baut die normierte Wochengewichtung für den Demo-Lauf."""
    weeks_in_range = (
        pd.date_range(start=start, end=end, freq="W-MON").isocalendar().week.unique()
    )
    weighting = build_week_weighting_from_weeks(weeks=weeks_in_range, weight=1.0)
    weighting = scale_week_weighting(weighting, DEMO_WEEK_SCALE)
    total = sum(weighting.values())
    # Normieren nur der Lesbarkeit halber - run_simulation normiert ohnehin
    # noch einmal auf den tatsächlich simulierten Zeitraum.
    return {k: v / total for k, v in weighting.items()} if total > 0 else weighting


def main() -> None:
    """Führt eine einjährige Demo-Simulation aus und zeigt die Standard-Diagramme."""
    start_date = date(2025, 1, 1)
    end_date = date(2025, 12, 31)

    peaks_df, all_meetings = run_simulation(
        start_date=start_date,
        end_date=end_date,
        profiles=DEMO_PROFILES,
        min_bg=0.4,
        max_bg=1.0,
        step_bg=0.1,
        employment_rate_variability=0.05,
        weeks_not_working=7,
        iterations=20,
        seed=42,
        min_cleardesk_hours=1.5,
        meeting_room_max_size=DEMO_MEETING_ROOM_MAX_SIZE,
        week_weighting=build_demo_week_weighting(start_date, end_date),
        meeting_size_dist=DEMO_MEETING_SIZE_DIST,
        meeting_duration_dist=DEMO_MEETING_DURATION_DIST,
        meeting_start_time_dist=DEMO_MEETING_START_TIME_DIST,
    )

    print(f"Tagespeaks im Ergebnis-Datensatz: {len(peaks_df)}")
    print(f"Meetings im Ergebnis-Datensatz:   {len(all_meetings)}")

    # Fixe Arbeitsplätze sind dauerhaft belegt und kommen zu jedem Tagespeak dazu
    total_fixed_employees = sum(
        int(profile.get("num_fixed_employees", 0)) for profile in DEMO_PROFILES.values()
    )
    plot_tagespeak(peaks_df, num_fixed_employees=total_fixed_employees)
    for room_size in DEMO_MEETING_ROOM_MAX_SIZE:
        plot_meetingrooms(all_meetings, room_size)
    plt.show()


if __name__ == "__main__":
    main()
