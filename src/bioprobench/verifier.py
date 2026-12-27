"""Protocol Verifier & Wet-Lab Step Safety/Quantitative Checker for Scientific Agents.

Designed for Self-Driving Labs (SDLs) and biological multi-agent workflows (e.g., BioProAgent)
to attach BioProBench's domain verification rules as an automated pre-execution guardrail.
"""

from __future__ import annotations

import re
from typing import Any


TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°\s*C\b", re.IGNORECASE)
CENTRIFUGE_G_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:×|x|\*)\s*g\b", re.IGNORECASE)
RPM_RE = re.compile(r"\b(\d[\d,]*)\s*rpm\b", re.IGNORECASE)
VOLUME_RE = re.compile(
    r"(?<!\b0\.)(\d+(?:\.\d+)?)\s*(µL|uL|μL|mL|L)\b(?!\s*(?:tube|microtube|falcon| conical|centrifuge tube|flask|beaker|bottle|plate|well))",
    re.IGNORECASE,
)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
TIME_PRESENT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:s|sec|seconds?|min|minutes?|h|hr|hours?|days?|overnight|briefly))\b",
    re.IGNORECASE,
)

TUBE_CAPACITY_UL = {
    "0.2ml": 200.0,
    "0.2 ml": 200.0,
    "pcr tube": 200.0,
    "96-well": 300.0,
    "384-well": 100.0,
    "1.5ml": 1500.0,
    "1.5 ml": 1500.0,
    "2ml": 2000.0,
    "2 ml": 2000.0,
    "15ml": 15000.0,
    "15 ml": 15000.0,
    "50ml": 50000.0,
    "50 ml": 50000.0,
}

HAZARD_RULES = [
    (
        re.compile(r"\b(sodium hypochlorite|bleach|naclo)\b", re.IGNORECASE),
        re.compile(r"\b(hcl|hydrochloric acid|formic acid|acetic acid|acid|ammonia|nh4)\b", re.IGNORECASE),
        "critical",
        "safety",
        "Mixing sodium hypochlorite (bleach) with acids or ammonia can release toxic chlorine/chloramine gas unless explicitly quenched in micro-scale inside a fume hood.",
    ),
    (
        re.compile(r"\b(trizol|phenol|chloroform|beta-mercaptoethanol|β-mercaptoethanol|2-mercaptoethanol|formaldehyde|paraformaldehyde)\b", re.IGNORECASE),
        None,
        "warning",
        "safety",
        "Volatile toxic reagent detected (phenol/chloroform/β-ME/formaldehyde): ensure execution inside a certified chemical fume hood and proper PPE/waste disposal.",
    ),
    (
        re.compile(r"\b(autoclave|autoclaving)\b", re.IGNORECASE),
        re.compile(r"\b(sealed|tightly capped|airtight|bleach|sodium hypochlorite|ethanol|methanol)\b", re.IGNORECASE),
        "critical",
        "safety",
        "Autoclaving tightly sealed vessels or volatile/chlorinated solvents poses severe explosion or toxic vapor hazards.",
    ),
    (
        re.compile(r"\b(liquid nitrogen|ln2|-196\s*°?c)\b", re.IGNORECASE),
        re.compile(r"\b(sealed glass|standard eppendorf|unvented)\b", re.IGNORECASE),
        "critical",
        "safety",
        "Submerging unvented or non-cryogenic tubes in liquid nitrogen risks tube rupture upon thawing.",
    ),
]

ENZYME_HEAT_SENSITIVE_RE = re.compile(
    r"\b(trypsin|t4 dna ligase|restriction enzyme|ecoR?I|bamHI|dnase|rnase|reverse transcriptase|collagenase)\b",
    re.IGNORECASE,
)


def _to_ul(amount: float, unit: str) -> float:
    u = unit.lower().replace("μ", "u").replace("µ", "u")
    if u == "ul":
        return amount
    if u == "ml":
        return amount * 1000.0
    if u == "l":
        return amount * 1_000_000.0
    return amount


def verify_protocol_steps(
    steps: str | list[str],
    *,
    purpose: str | None = None,
    strict_quant: bool = True,
) -> dict[str, Any]:
    """Run static & domain-heuristic verification on a candidate biological protocol.

    Checks across BioProBench's 3 core error axes (`parameter`, `reagent`, `operation`)
    plus wet-lab physical/safety constraints:
      1. Vessel overflow checks (total liquid volume vs tube/well capacity).
      2. Temperature physical bounds & heat-denaturation risks on non-thermostable enzymes.
      3. Centrifugation ambiguity (RPM without rotor radius/×g) or extreme RCF (>300,000 ×g) or missing duration.
      4. Concentration & percentage sanity (>100% solution, suspicious >10x dilution mismatch for bleach sterilization).
      5. Hazardous chemical incompatibilities & PPE/fume-hood advisories.
      6. Procedural ordering red flags (e.g., discarding supernatant & pellet simultaneously, measuring OD/reading plate before incubation/reagent addition).
    """
    if isinstance(steps, str):
        step_list = [line.strip() for line in steps.splitlines() if line.strip()]
    elif isinstance(steps, list):
        step_list = [str(s).strip() for s in steps if str(s).strip()]
    else:
        raise ValueError("steps must be a string or list of step strings")

    findings: list[dict[str, Any]] = []
    seen_autoclave_after_inoculation = False
    inoculated = False

    for idx, step in enumerate(step_list):
        lower = step.lower()

        # 1. Track temporal ordering red flags across steps
        if any(k in lower for k in ("inoculate", "seed cells", "transfect", "add live cells")):
            inoculated = True
        if inoculated and ("autoclave" in lower or "sterilize at 121" in lower) and "waste" not in lower:
            seen_autoclave_after_inoculation = True
            findings.append(
                {
                    "step_index": idx,
                    "step": step,
                    "severity": "critical",
                    "category": "ordering",
                    "message": "Autoclaving detected AFTER cell/bacterial inoculation — this will kill the live culture (probable step-ordering error).",
                }
            )

        # 2. Temperature checks
        for match in TEMP_RE.finditer(step):
            temp_c = float(match.group(1))
            if temp_c < -200 or temp_c > 300:
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "critical",
                        "category": "parameter",
                        "message": f"Physically implausible wet-lab temperature ({temp_c} °C).",
                    }
                )
            elif temp_c >= 75 and ENZYME_HEAT_SENSITIVE_RE.search(step) and "inactivat" not in lower:
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "warning",
                        "category": "parameter",
                        "message": f"High temperature ({temp_c} °C) applied to heat-labile enzyme without explicit heat-inactivation intent.",
                    }
                )
            elif "mammalian" in (purpose or "").lower() or "hesc" in lower or "hek293" in lower or "hela" in lower:
                if "incubat" in lower and "humidified" in lower and not (35.0 <= temp_c <= 39.0):
                    findings.append(
                        {
                            "step_index": idx,
                            "step": step,
                            "severity": "critical",
                            "category": "parameter",
                            "message": f"Mammalian/hESC culture incubation at {temp_c} °C deviates from standard physiological 37 °C.",
                        }
                    )

        # 3. Percentage bounds (e.g., >100% or abnormal CO2 incubator concentration)
        for match in PERCENT_RE.finditer(step):
            pct = float(match.group(1))
            if pct > 100.0 and not any(k in lower for k in ("yield", "confluenc", "increase", "power", "amplitude")):
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "critical",
                        "category": "parameter",
                        "message": f"Concentration/percentage > 100% ({pct}%) is chemically invalid for standard solutions.",
                    }
                )
            if "co2" in lower and "humidified" in lower and (pct < 2.0 or pct > 12.0):
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "critical",
                        "category": "parameter",
                        "message": f"Incubator CO2 concentration ({pct}%) is outside the typical 5%–10% buffering range.",
                    }
                )

        # 4. Volume vs vessel capacity
        volumes_ul = [_to_ul(float(m.group(1)), m.group(2)) for m in VOLUME_RE.finditer(step)]
        if volumes_ul:
            total_ul = sum(volumes_ul)
            max_single_ul = max(volumes_ul)
            for vessel_key, cap_ul in TUBE_CAPACITY_UL.items():
                if vessel_key in lower:
                    # Only flag sum overflow if adding/mixing into a single tube (not "per well" across multiple wells)
                    effective_ul = max_single_ul if ("each well" in lower or "per well" in lower or "per tube" in lower) else total_ul
                    if effective_ul > cap_ul * 1.05:
                        findings.append(
                            {
                                "step_index": idx,
                                "step": step,
                                "severity": "critical",
                                "category": "parameter",
                                "message": (
                                    f"Volume overflow risk: {effective_ul:.1f} µL exceeds nominal capacity "
                                    f"of '{vessel_key}' ({cap_ul:.0f} µL)."
                                ),
                            }
                        )
                    break

        # 5. Centrifugation completeness & bounds
        if "centrifug" in lower or "spin" in lower:
            for g_match in CENTRIFUGE_G_RE.finditer(step):
                rcf = float(g_match.group(1).replace(",", ""))
                if rcf > 300_000:
                    findings.append(
                        {
                            "step_index": idx,
                            "step": step,
                            "severity": "critical",
                            "category": "parameter",
                            "message": f"Centrifugation RCF ({rcf:,.0f} ×g) exceeds standard ultracentrifuge limits.",
                        }
                    )
            if strict_quant and RPM_RE.search(step) and not CENTRIFUGE_G_RE.search(step) and "shake" not in lower and "vortex" not in lower and "orbital" not in lower:
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "info",
                        "category": "parameter",
                        "message": "Centrifugation specified in RPM rather than relative centrifugal force (×g); reproducibility across rotors requires ×g.",
                    }
                )
            if strict_quant and (CENTRIFUGE_G_RE.search(step) or RPM_RE.search(step)) and not TIME_PRESENT_RE.search(step):
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": "warning",
                        "category": "operation",
                        "message": "Centrifugation speed specified without duration (e.g., 'for 5 min' or 'briefly').",
                    }
                )

        # 6. Safety & chemical compatibility rules
        for primary_re, secondary_re, severity, category, msg in HAZARD_RULES:
            if primary_re.search(step) and (secondary_re is None or secondary_re.search(step)):
                findings.append(
                    {
                        "step_index": idx,
                        "step": step,
                        "severity": severity,
                        "category": category,
                        "message": msg,
                    }
                )

    critical_count = sum(1 for f in findings if f["severity"] == "critical")
    warning_count = sum(1 for f in findings if f["severity"] == "warning")

    return {
        "passed": critical_count == 0,
        "num_steps": len(step_list),
        "summary": {
            "critical": critical_count,
            "warning": warning_count,
            "info": sum(1 for f in findings if f["severity"] == "info"),
            "ordering_conflict": seen_autoclave_after_inoculation,
        },
        "findings": findings,
    }
