"""
MedRef Clinical Rule Engine v5.5
Deterministic Rule-Based Clinical Decision Engine
Calculates explicit actions (STOP, HOLD, REDUCE DOSE) and safety requirements prior to LLM
narrative generation. It only reports hazards: a drug without one is NOT CHECKED, never "safe".
"""

from typing import Dict, List, Any, Optional

NOT_CHECKED = {
    "action": "NOT CHECKED",
    "reason": "No built-in rule matches the details given. This does not mean it is safe."
}

class ClinicalRuleEngine:
    @staticmethod
    def evaluate_patient_medications(
        question_text: str,
        detected_drugs: List[str],
        patient_labs: Dict[str, float] = None
    ) -> Dict[str, Any]:
        """
        Deterministically evaluates patient medications and labs against clinical rules.
        """
        import re as regex
        
        # Normalize: ensure detected_drugs is always a list, never None
        if detected_drugs is None:
            detected_drugs = []
        
        q_lower = question_text.lower().replace("lanoxin", "digoxin")
        
        # Extract lab values from prompt if not explicitly provided
        labs = dict(patient_labs or {})
        if "egfr" not in labs:
            egfr_match = regex.search(r'(?:egfr|gfr)(?:\s*\([^\)]*\))?(?:\s*(?:[=:|]|is|level|of)(?![a-z]))*\s*([0-9]+(?:\.[0-9]+)?)', q_lower)
            if egfr_match:
                labs["egfr"] = float(egfr_match.group(1))
                
        if "potassium" not in labs and "k" not in labs:
            # Not "week 6", "vitamin K 10 mg" or "potassium 20 mEq": a dose, not a blood level
            k_match = regex.search(r'(?:potassium|(?<!vitamin )\bk(?=[\s+=:(]))\+?(?:\s*\([^\)]*\))?(?:\s*(?:[=:|]|is|level|of)(?![a-z]))*\s*([0-9](?:\.[0-9]+)?)(?![0-9]|[0-9.]*\s*(?:mg|meq\s+(?:tab|cap|supp|oral|daily|once|twice|bid|po\b)))', q_lower)
            if k_match:
                labs["potassium"] = float(k_match.group(1))
                
        if "k" in labs:
            labs["potassium"] = labs.pop("k")
        digoxin_above = False
        if "digoxin" not in labs:
            # Not "digoxin 0.25 mg" or "digoxin level 6 hours after the dose". Without ng/mL it needs the word "level".
            # shortcut: a level in nmol/L is not read, convert it (ng/mL = nmol/L x 0.78) if users write that unit
            dose = r'(?:\s+[0-9.]+\s*(?:mg|mcg|µg)(?![a-z/])(?:[\s,;(]|daily|once|twice|a day|od|bid|oral|po|and|with|has|a|serum)*)?'
            link = r'(?:\s|[=:|(,]|(?:is|was|of|at|now|today|came back)(?![a-z]))*'
            level = r'(?:level|concentration|conc|trough)s?\b'
            number = r'((?:>=?|≥|above|over|exceeds|(?:more|greater|higher) than)\s*)?([0-9]+(?:\.[0-9]+)?)(?![0-9]|\.[0-9])'
            to_number = r'(?:\s*(?:-|–|to)\s*[0-9.]+)?\s*-?\s*'
            per_ml = to_number + r'(?:ng\s*/\s*ml|(?:mcg|µg|ug)\s*/\s*l)\b'
            not_level = f'(?!{to_number}' + r'(?:[a-zµ]+\s*/|mg|mcg|µg|ug|nmol|times|x\b|%|days?\b|h\b|hrs?\b|hours?\b|weeks?\b|months?\b))'
            digoxin_match = (
                regex.search(f'digoxin{dose}(?:{link}{level})*{link}{number}{per_ml}', q_lower)
                or regex.search(f'digoxin{dose}{link}{level}{link}{number}{not_level}', q_lower)
                or regex.search(f'{level}{link}digoxin{link}{number}{not_level}', q_lower)
            )
            if digoxin_match:
                digoxin_above = bool(digoxin_match.group(1))
                labs["digoxin"] = float(digoxin_match.group(2))

        # NaN: every comparison with it is False, so no rule fires on a value nobody gave
        potassium = labs.get("potassium", float("nan"))
        egfr = labs.get("egfr", float("nan"))
        # Lanoxin label: toxicity is "usually associated with digoxin levels greater than 2 ng/mL"
        digoxin_level = labs.get("digoxin", float("nan"))
        digoxin_toxic = digoxin_level > 2 or (digoxin_above and digoxin_level == 2)
        digoxin_shown = f"{'above ' if digoxin_above else ''}{digoxin_level} ng/mL"
        
        med_decisions: Dict[str, Dict[str, str]] = {}
        major_interactions: List[Dict[str, str]] = []
        mandatory_monitoring: List[str] = []
        immediate_dangers: List[str] = []

        # Track active drugs
        has_drug = lambda name: any(name in d.lower() for d in detected_drugs) or (name in q_lower)

        named = lambda *names: next(n for n in names if has_drug(n)).capitalize()

        is_pregnant = any(w in q_lower for w in ["pregnant", "pregnancy", "gestation"])

        # ----------------------------------------------------
        # 1. IMMEDIATE LIFE-THREATENING HAZARDS (Independent checks)
        # ----------------------------------------------------
        if is_pregnant and (has_drug("enalapril") or has_drug("lisinopril") or has_drug("ramipril") or has_drug("losartan") or has_drug("valsartan")):
            ace_name = "Enalapril" if has_drug("enalapril") else ("Lisinopril" if has_drug("lisinopril") else "ACE inhibitor/ARB")
            immediate_dangers.append(
                f"BOXED WARNING - FETAL TOXICITY IN PREGNANCY ({ace_name}): Discontinue immediately when pregnancy is detected. "
                "Causes severe fetal renal dysgenesis, oligohydramnios, skull hypoplasia, and fetal death."
            )

        if potassium >= 6.0:
            immediate_dangers.append(
                f"CRITICAL HYPERKALEMIA (K+ = {potassium} mEq/L): Severe risk of fatal cardiac arrhythmias / AV block. "
                "Stat ECG required; administer IV Calcium Gluconate, Insulin + Dextrose, and immediately HOLD all potassium-retaining agents."
            )
        elif potassium >= 5.5:
            immediate_dangers.append(
                f"HYPERKALEMIA (K+ = {potassium} mEq/L): High risk of cardiac arrhythmias. Hold Spironolactone and all potassium-retaining agents."
            )
            
        if egfr < 30 and has_drug("metformin"):
            immediate_dangers.append(
                f"CONTRAINDICATED METFORMIN IN STAGE 4/5 CKD (eGFR = {egfr} mL/min): Severe risk of fatal Metformin-Associated Lactic Acidosis (MALA). Stop Metformin immediately."
            )

        if digoxin_toxic:
            immediate_dangers.append(
                f"POSSIBLE DIGOXIN TOXICITY (digoxin level: {digoxin_shown}): The US Lanoxin label says toxicity is usually seen above 2 ng/mL. "
                "Stop digoxin and place the patient on a cardiac monitor. Check potassium, other electrolytes and kidney function. "
                "Dangerous arrhythmias or hyperkalemia may need Digoxin Immune Fab. A sample taken less than 6 hours after a dose can read high."
            )

        # ----------------------------------------------------
        # 2. DETERMINISTIC MEDICATION DECISIONS & RATIONALE
        # ----------------------------------------------------
        # Spironolactone / Finerenone
        if has_drug("spironolactone") or has_drug("finerenone") or has_drug("eplerenone"):
            mra_name = "Spironolactone" if has_drug("spironolactone") else ("Finerenone" if has_drug("finerenone") else "Eplerenone")
            if is_pregnant:
                med_decisions[mra_name] = {
                    "action": "STOP",
                    "reason": "CONTRAINDICATED IN PREGNANCY & HYPERKALEMIA: Antiandrogenic effects risk feminization of male fetus; high risk of severe hyperkalemia."
                }
            elif potassium >= 5.5:
                med_decisions[mra_name] = {
                    "action": "HOLD",
                    "reason": f"Severe hyperkalemia (K+ {potassium} mEq/L > 5.5 mEq/L safety cut-off). Hold drug now; reassess after K+ drops < 5.0 mEq/L."
                }
            elif egfr < 30:
                med_decisions[mra_name] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Advanced CKD (eGFR {egfr} mL/min). Reduce dose to 12.5mg-25mg every other day with frequent K+ monitoring."
                }
            else:
                med_decisions[mra_name] = NOT_CHECKED

        # Metformin
        if has_drug("metformin"):
            if egfr < 30:
                med_decisions["Metformin XR"] = {
                    "action": "STOP",
                    "reason": f"eGFR {egfr} mL/min is below the absolute 30 mL/min discontinuation threshold for lactic acidosis prevention."
                }
            elif egfr < 45:
                med_decisions["Metformin XR"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"eGFR {egfr} mL/min requires maximum 1000mg/day limit and close renal monitoring."
                }
            else:
                med_decisions["Metformin XR"] = NOT_CHECKED

        # Sacubitril/Valsartan (Entresto)
        if has_drug("sacubitril") or has_drug("entresto") or has_drug("valsartan"):
            if has_drug("enalapril") or has_drug("lisinopril") or has_drug("ramipril"):
                med_decisions["Sacubitril/Valsartan"] = {
                    "action": "HOLD",
                    "reason": "CONTRAINDICATED COMBINATION: Mandatory 36-hour washout required between ACEi (Enalapril/Lisinopril) and Sacubitril/Valsartan to prevent life-threatening angioedema."
                }
            elif egfr < 30:
                med_decisions["Sacubitril/Valsartan"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"eGFR {egfr} mL/min is not an absolute contraindication, but requires starting at low dose (24/26mg BID) with close renal/K+ monitoring."
                }
            else:
                med_decisions["Sacubitril/Valsartan"] = NOT_CHECKED

        # Digoxin
        if has_drug("digoxin"):
            if digoxin_toxic:
                med_decisions["Digoxin"] = {
                    "action": "HOLD",
                    "reason": f"Digoxin level: {digoxin_shown}. The US Lanoxin label says toxicity is usually seen above 2 ng/mL. Hold digoxin now and assess for toxicity."
                    + (" If it is restarted, halve the dose: Amiodarone raises digoxin levels." if has_drug("amiodarone") else "")
                }
            elif has_drug("amiodarone"):
                med_decisions["Digoxin"] = {
                    "action": "REDUCE DOSE",
                    "reason": "Amiodarone inhibits P-gp, increasing serum Digoxin concentrations by 70-100%. Reduce Digoxin dose by 50% immediately; target trough 0.5-0.9 ng/mL."
                }
            else:
                med_decisions["Digoxin"] = NOT_CHECKED

        # Amiodarone
        if has_drug("amiodarone"):
            med_decisions["Amiodarone"] = NOT_CHECKED

        # Clarithromycin
        if has_drug("clarithromycin"):
            if has_drug("atorvastatin") or has_drug("simvastatin"):
                med_decisions["Clarithromycin"] = {
                    "action": "HOLD",
                    "reason": "Potent CYP3A4 inhibitor that increases Statin AUC 4-5 fold, risking severe rhabdomyolysis and acute renal failure. Switch antibiotic to Azithromycin."
                }
            elif has_drug("warfarin"):
                med_decisions["Clarithromycin"] = {
                    "action": "REDUCE DOSE",
                    "reason": "Inhibits CYP2C9 metabolism of Warfarin, causing major INR surge and bleeding risk. Monitor INR closely."
                }
            else:
                med_decisions["Clarithromycin"] = NOT_CHECKED

        # Atorvastatin
        if has_drug("atorvastatin") or has_drug("simvastatin"):
            stat_name = "Atorvastatin" if has_drug("atorvastatin") else "Simvastatin"
            if has_drug("clarithromycin"):
                med_decisions[stat_name] = {
                    "action": "HOLD",
                    "reason": "Temporarily hold statin therapy while on Clarithromycin to prevent CYP3A4-mediated rhabdomyolysis."
                }
            else:
                med_decisions[stat_name] = NOT_CHECKED

        # Warfarin
        if has_drug("warfarin"):
            if has_drug("clarithromycin") or has_drug("amiodarone"):
                med_decisions["Warfarin"] = {
                    "action": "REDUCE DOSE",
                    "reason": "CYP2C9/P-gp inhibition by concurrent Amiodarone/Clarithromycin increases INR and bleeding risk. Reduce dose and check INR in 3-5 days."
                }
            else:
                med_decisions["Warfarin"] = NOT_CHECKED

        # Metoprolol Succinate
        if has_drug("metoprolol"):
            med_decisions["Metoprolol Succinate"] = NOT_CHECKED

        # Empagliflozin / Dapagliflozin
        if has_drug("empagliflozin") or has_drug("dapagliflozin") or has_drug("canagliflozin"):
            sglt2_name = "Empagliflozin" if has_drug("empagliflozin") else ("Dapagliflozin" if has_drug("dapagliflozin") else "Canagliflozin")
            if is_pregnant:
                med_decisions[sglt2_name] = {
                    "action": "STOP",
                    "reason": "CONTRAINDICATED IN PREGNANCY (2nd/3rd Trimester). Discontinue SGLT2 inhibitors due to risk of adverse renal pelvic and tubule dilatation in fetus."
                }
            else:
                med_decisions[sglt2_name] = NOT_CHECKED

        # Colchicine
        if has_drug("colchicine"):
            if has_drug("fluconazole") or has_drug("ketoconazole") or has_drug("clarithromycin"):
                med_decisions["Colchicine"] = {
                    "action": "HOLD",
                    "reason": "Contraindicated: Strong P-gp/CYP3A4 inhibition with Fluconazole/Macrolide in renal impairment risks fatal colchicine toxicity (rhabdomyolysis & bone marrow suppression)."
                }
            elif egfr < 30:
                med_decisions["Colchicine"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Advanced CKD (eGFR {egfr} mL/min). Reduce colchicine dose by 50% or extend dosing interval."
                }
            else:
                med_decisions["Colchicine"] = NOT_CHECKED

        # Fluconazole
        if has_drug("fluconazole"):
            if has_drug("colchicine"):
                med_decisions["Fluconazole"] = {
                    "action": "HOLD",
                    "reason": "Strong P-gp/CYP3A4 inhibitor causing colchicine accumulation in CKD. Consider alternative antifungal (e.g. Echinocandin or Nystatin) to prevent severe toxicity."
                }
            else:
                med_decisions["Fluconazole"] = NOT_CHECKED

        # Allopurinol
        if has_drug("allopurinol"):
            if egfr < 30:
                med_decisions["Allopurinol"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Severe renal impairment (eGFR {egfr} mL/min). Maximum starting dose 50mg daily; titrate cautiously to prevent hypersensitivity (AHS)."
                }
            elif egfr < 60:
                med_decisions["Allopurinol"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Moderate CKD (eGFR {egfr} mL/min). Reduce dose (max 100-200mg/day) to prevent oxypurinol accumulation."
                }
            else:
                med_decisions["Allopurinol"] = NOT_CHECKED

        # Dabigatran / Apixaban / Rivaroxaban
        if has_drug("dabigatran") or has_drug("apixaban") or has_drug("rivaroxaban"):
            doac_name = "Dabigatran" if has_drug("dabigatran") else ("Apixaban" if has_drug("apixaban") else "Rivaroxaban")
            if egfr < 30:
                med_decisions[doac_name] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Renal clearance (eGFR {egfr} mL/min). Dose reduction required to prevent severe accumulation and major hemorrhage."
                }
            else:
                med_decisions[doac_name] = NOT_CHECKED

        # Ticagrelor / Clopidogrel
        if has_drug("ticagrelor") or has_drug("clopidogrel"):
            p2y12_name = "Ticagrelor" if has_drug("ticagrelor") else "Clopidogrel"
            if has_drug("fluconazole"):
                med_decisions[p2y12_name] = {
                    "action": "REDUCE DOSE",
                    "reason": "Fluconazole inhibits CYP3A4, significantly increasing Ticagrelor exposure and bleeding risk. Monitor closely for signs of hemorrhage."
                }
            else:
                med_decisions[p2y12_name] = NOT_CHECKED

        # Lisinopril / Enalapril / Losartan
        if has_drug("lisinopril") or has_drug("enalapril") or has_drug("losartan"):
            acei_name = "Lisinopril" if has_drug("lisinopril") else ("Enalapril" if has_drug("enalapril") else "Losartan")
            if is_pregnant:
                med_decisions[acei_name] = {
                    "action": "STOP",
                    "reason": "CONTRAINDICATED IN PREGNANCY (FDA Boxed Warning: Fetal Toxicity). Discontinue immediately when pregnancy is detected to prevent severe fetal renal dysgenesis, oligohydramnios, skull hypoplasia, and fetal death."
                }
            elif potassium >= 5.5:
                med_decisions[acei_name] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Moderate hyperkalemia (K+ {potassium} mEq/L). Reduce dose by 50% and monitor serum potassium closely."
                }
            else:
                med_decisions[acei_name] = NOT_CHECKED

        # Linezolid
        if has_drug("linezolid"):
            if has_drug("fluoxetine") or has_drug("sumatriptan") or has_drug("tramadol") or has_drug("sertraline"):
                med_decisions["Linezolid"] = {
                    "action": "HOLD",
                    "reason": "Reversible non-selective MAO inhibitor: Concurrent use with serotonergic drugs (Fluoxetine, Sumatriptan, Tramadol) causes life-threatening Serotonin Syndrome. Switch antibiotic to Vancomycin or Daptomycin."
                }
            else:
                med_decisions["Linezolid"] = NOT_CHECKED

        # Fluoxetine
        if has_drug("fluoxetine"):
            if has_drug("linezolid"):
                med_decisions["Fluoxetine"] = {
                    "action": "HOLD",
                    "reason": "Potent SSRI: Concurrent Linezolid (MAOI) therapy risks severe Serotonin Syndrome (hyperthermia, autonomic instability, clonus). Require 5-week washout before MAOI."
                }
            else:
                med_decisions["Fluoxetine"] = NOT_CHECKED

        # Sumatriptan
        if has_drug("sumatriptan"):
            if has_drug("linezolid"):
                med_decisions["Sumatriptan"] = {
                    "action": "HOLD",
                    "reason": "Contraindicated with MAO inhibitors like Linezolid due to severe serotonergic vasospastic reaction and Serotonin Syndrome."
                }
            else:
                med_decisions["Sumatriptan"] = NOT_CHECKED

        # Aceclofenac / NSAIDs
        if has_drug("aceclofenac") or has_drug("ibuprofen") or has_drug("naproxen") or has_drug("ketorolac") or has_drug("diclofenac"):
            nsaid_name = "Aceclofenac" if has_drug("aceclofenac") else ("Ibuprofen" if has_drug("ibuprofen") else "NSAID")
            if egfr < 30 or (potassium >= 5.5 and (has_drug("enalapril") or has_drug("lisinopril") or has_drug("losartan"))):
                med_decisions[nsaid_name] = {
                    "action": "STOP",
                    "reason": (
                        f"Contraindicated in severe AKI/CKD (eGFR {egfr} mL/min)." if egfr < 30
                        else f"High potassium (K+ {potassium} mEq/L) with an ACE inhibitor/ARB: an NSAID can raise potassium further and harm the kidneys."
                    )
                }
            else:
                med_decisions[nsaid_name] = NOT_CHECKED

        # Vancomycin
        if has_drug("vancomycin"):
            if egfr < 30 or has_drug("tazobactam") or has_drug("zosyn") or has_drug("piperacillin"):
                med_decisions["Vancomycin"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"{f'Renal impairment (eGFR {egfr} mL/min)' if egfr < 30 else 'Synergistic AKI risk with Pip-Tazo'}. Dose per AUC/MIC (target 400-600) and monitor trough levels."
                }
            else:
                med_decisions["Vancomycin"] = NOT_CHECKED

        # Piperacillin/Tazobactam (Zosyn)
        if has_drug("tazobactam") or has_drug("zosyn") or has_drug("piperacillin"):
            if has_drug("vancomycin"):
                med_decisions["Piperacillin/Tazobactam"] = {
                    "action": "HOLD",
                    "reason": "Synergistic AKI risk with Vancomycin. Evaluate culture clearance; consider de-escalation to Cefepime or Meropenem for renal protection during Vancomycin co-therapy."
                }
            elif egfr < 50:
                med_decisions["Piperacillin/Tazobactam"] = {
                    "action": "REDUCE DOSE",
                    "reason": f"Renal impairment (eGFR {egfr} mL/min). Dose adjustment required (2.25g q6h or 3.375g q6h)."
                }
            else:
                med_decisions["Piperacillin/Tazobactam"] = NOT_CHECKED

        # Furosemide
        if has_drug("furosemide") or has_drug("torsemide") or has_drug("bumetanide"):
            diuretic_name = "Furosemide" if has_drug("furosemide") else "Loop Diuretic"
            med_decisions[diuretic_name] = NOT_CHECKED

        # Tramadol
        if has_drug("tramadol"):
            if has_drug("linezolid") or has_drug("fluoxetine"):
                med_decisions["Tramadol"] = {
                    "action": "HOLD",
                    "reason": "Inhibits serotonin reuptake: Concurrent Linezolid (MAOI) or Fluoxetine risks Serotonin Syndrome and lowers seizure threshold. Switch to non-serotonergic analgesic."
                }
            else:
                med_decisions["Tramadol"] = NOT_CHECKED

        # 100% Medication Coverage Guarantee: Ensure every prescribed drug has an entry in Section 2 table
        for raw_d in (detected_drugs or []):
            if not raw_d or raw_d.lower() in ("general clinical evidence", "patient scenario"):
                continue
            clean_d = raw_d.strip().capitalize()
            if not any(clean_d.lower() in k.lower() or k.lower() in clean_d.lower() for k in med_decisions.keys()):
                med_decisions[clean_d] = NOT_CHECKED

        # ----------------------------------------------------
        # 3. MAJOR INTERACTION ENGINE MATRIX
        # ----------------------------------------------------
        if has_drug("amiodarone") and has_drug("digoxin"):
            major_interactions.append({
                "pair": "Amiodarone ↔ Digoxin",
                "severity": "CRITICAL",
                "mechanism": "Amiodarone inhibits P-gp efflux, surging serum Digoxin concentrations by 70-100%, causing severe bradycardia, AV block, and fatal arrhythmias. "
                + ("Hold Digoxin now; halve the dose if it is restarted." if digoxin_toxic else "Mandatory 50% Digoxin dose reduction.")
            })
        if has_drug("clarithromycin") and (has_drug("atorvastatin") or has_drug("simvastatin")):
            major_interactions.append({
                "pair": f"Clarithromycin ↔ {named('atorvastatin', 'simvastatin')}",
                "severity": "HIGH",
                "mechanism": f"Clarithromycin strongly inhibits CYP3A4 hepatic metabolism, increasing {named('atorvastatin', 'simvastatin')} plasma AUC 4-5 fold, causing severe rhabdomyolysis, myoglobinuria, and AKI."
            })
        if has_drug("clarithromycin") and has_drug("warfarin"):
            major_interactions.append({
                "pair": "Clarithromycin ↔ Warfarin",
                "severity": "HIGH",
                "mechanism": "Clarithromycin inhibits CYP2C9 Warfarin breakdown, precipitating acute elevation of INR and major gastrointestinal/intracranial bleeding."
            })
        if has_drug("amiodarone") and has_drug("warfarin"):
            major_interactions.append({
                "pair": "Amiodarone ↔ Warfarin",
                "severity": "HIGH",
                "mechanism": "Amiodarone inhibits CYP2C9 and P-gp, potentiating Warfarin anticoagulant activity and significantly increasing bleeding risk."
            })
        if (has_drug("spironolactone") or has_drug("finerenone")) and (has_drug("sacubitril") or has_drug("entresto")):
            major_interactions.append({
                "pair": f"{named('spironolactone', 'finerenone')} ↔ Sacubitril/Valsartan",
                "severity": "MODERATE/HIGH",
                "mechanism": "Synergistic hyperkalemia risk cascade via dual RAAS/MRA blockade, requiring close serum potassium monitoring."
            })
        if has_drug("fluconazole") and has_drug("colchicine"):
            major_interactions.append({
                "pair": "Fluconazole ↔ Colchicine",
                "severity": "CRITICAL",
                "mechanism": "Fluconazole strongly inhibits CYP3A4 and P-gp, surging Colchicine plasma levels and precipitating fatal bone marrow suppression and rhabdomyolysis in renal impairment."
            })
        if has_drug("fluconazole") and has_drug("ticagrelor"):
            major_interactions.append({
                "pair": "Fluconazole ↔ Ticagrelor",
                "severity": "HIGH",
                "mechanism": "Fluconazole inhibits CYP3A4 metabolism of Ticagrelor, increasing plasma exposure and systemic bleeding risk."
            })
        if (has_drug("dabigatran") or has_drug("apixaban")) and has_drug("ticagrelor") and has_drug("aspirin"):
            major_interactions.append({
                "pair": f"{named('dabigatran', 'apixaban')} ↔ Ticagrelor ↔ Aspirin",
                "severity": "HIGH",
                "mechanism": "Triple antithrombotic therapy markedly elevates major gastrointestinal and intracranial bleeding risks; limit duration post-PCI."
            })
        if has_drug("linezolid") and (has_drug("fluoxetine") or has_drug("sertraline")):
            major_interactions.append({
                "pair": f"Linezolid ↔ {named('fluoxetine', 'sertraline')}",
                "severity": "CRITICAL",
                "mechanism": "Linezolid non-selective MAO inhibition combined with SSRI action triggers fatal Serotonin Syndrome (hyperthermia, rigidity, autonomic failure)."
            })
        if has_drug("linezolid") and has_drug("sumatriptan"):
            major_interactions.append({
                "pair": "Linezolid ↔ Sumatriptan",
                "severity": "CRITICAL",
                "mechanism": "Linezolid MAO inhibition impairs Sumatriptan clearance, precipitating severe vasospastic reactions and serotonin toxicity."
            })
        if has_drug("linezolid") and has_drug("tramadol"):
            major_interactions.append({
                "pair": "Linezolid ↔ Tramadol",
                "severity": "HIGH",
                "mechanism": "Dual serotonergic stimulation and MAO inhibition increases risks of Serotonin Syndrome and severe seizure activity."
            })
        if (has_drug("aceclofenac") or has_drug("ibuprofen") or has_drug("naproxen")) and (has_drug("enalapril") or has_drug("lisinopril") or has_drug("losartan")) and (has_drug("furosemide") or has_drug("torsemide")):
            major_interactions.append({
                "pair": f"{named('aceclofenac', 'ibuprofen', 'naproxen')} ↔ {named('enalapril', 'lisinopril', 'losartan')} ↔ {named('furosemide', 'torsemide')}",
                "severity": "CRITICAL",
                "mechanism": "Triple Whammy DDI: NSAID afferent arteriolar constriction + ACEi efferent arteriolar vasodilation + Diuretic volume depletion causes severe acute kidney injury (AKI Stage 3)."
            })
        if has_drug("vancomycin") and (has_drug("tazobactam") or has_drug("zosyn") or has_drug("piperacillin")):
            major_interactions.append({
                "pair": "Vancomycin ↔ Piperacillin/Tazobactam",
                "severity": "HIGH",
                "mechanism": "Synergistic nephrotoxicity: Combined administration induces acute tubular injury and interstitial nephritis, causing rapid elevation in serum creatinine."
            })

        # ----------------------------------------------------
        # 4. MANDATORY MONITORING MATRIX (Dynamic — only include items relevant to active drugs)
        # ----------------------------------------------------
        mandatory_monitoring = []

        # Baseline monitoring, only once there is a lab value or a hazard to follow up
        if labs or any(d is not NOT_CHECKED for d in med_decisions.values()):
            mandatory_monitoring.append("Serum Potassium (K+): Check weekly during CKD/RAAS/diuretic therapy; q24-48h if acutely abnormal.")
            mandatory_monitoring.append("Serum Creatinine & eGFR: Check baseline and 1-2 weeks after any RAAS/MRA/SGLT2i adjustment.")

        # Anticoagulant monitoring
        if has_drug("warfarin"):
            mandatory_monitoring.append("Target INR (2.0-3.0): Check INR q3-5 days during concurrent Amiodarone or Clarithromycin initiation/discontinuation.")
        if has_drug("dabigatran") or has_drug("apixaban") or has_drug("rivaroxaban"):
            mandatory_monitoring.append("DOAC Renal Clearance: Check eGFR every 6 months; more frequently in CKD or acute illness to adjust DOAC dose.")

        # Digoxin monitoring
        if has_drug("digoxin"):
            mandatory_monitoring.append("Serum Digoxin Level: Repeat it before any restart, at least 6 hours after the last dose." if digoxin_toxic else "Serum Digoxin Trough Level: Target 0.5-0.9 ng/mL for HFrEF; recheck 7-10 days after 50% dose reduction with Amiodarone.")

        # Statin + Macrolide monitoring
        if has_drug("atorvastatin") or has_drug("simvastatin") or has_drug("clarithromycin") or has_drug("fluconazole"):
            mandatory_monitoring.append("Creatine Kinase (CK): Baseline and immediate recheck if muscle pain, weakness, or dark urine develops (Statin + CYP3A4 inhibitor DDI).")

        # LFT monitoring
        lft_drugs = [d.title() for d in ["amiodarone", "atorvastatin", "simvastatin", "rosuvastatin"] if has_drug(d)]
        if lft_drugs:
            mandatory_monitoring.append(f"Liver Function Tests (AST/ALT, Bilirubin): Check baseline, at 1 month, and q6 months for {', '.join(lft_drugs)} therapy.")

        # QTc / ECG monitoring
        ecg_drugs = [d.title() for d in ["amiodarone", "clarithromycin", "linezolid", "fluconazole", "digoxin", "metoprolol"] if has_drug(d)]
        if ecg_drugs:
            mandatory_monitoring.append(f"12-Lead ECG: Monitor QTc interval and PR interval/AV conduction for {', '.join(ecg_drugs)} therapy.")

        # Heart rate / BP monitoring for cardiac drugs
        if has_drug("metoprolol") or has_drug("amiodarone") or has_drug("digoxin"):
            mandatory_monitoring.append("Resting Heart Rate & Blood Pressure: Monitor daily (target HR 55-80 bpm, SBP > 90 mmHg) due to AV-nodal blockade.")

        # Heart failure volume status
        if has_drug("sacubitril") or has_drug("spironolactone") or has_drug("empagliflozin") or has_drug("dapagliflozin"):
            mandatory_monitoring.append("Daily Weight & Volume Status: Weigh daily in morning; report weight gain > 2-3 lbs in 24h or 5 lbs in a week.")
            mandatory_monitoring.append("Urine Output & AKI Surveillance: Target > 0.5 mL/kg/h; monitor for oliguria in CKD.")

        # Serotonin Syndrome monitoring
        if has_drug("linezolid") or has_drug("fluoxetine") or has_drug("tramadol") or has_drug("sumatriptan"):
            mandatory_monitoring.append("Serotonin Syndrome Surveillance: Monitor for hyperthermia, muscle rigidity, clonus, autonomic instability; discontinue all serotonergic agents immediately if suspected.")

        # Colchicine toxicity monitoring
        if has_drug("colchicine"):
            mandatory_monitoring.append("Colchicine Toxicity: Monitor CBC weekly for myelosuppression and CK for rhabdomyolysis during CYP3A4/P-gp inhibitor co-therapy.")

        # Electrolyte monitoring
        if has_drug("digoxin") or has_drug("amiodarone") or has_drug("spironolactone"):
            mandatory_monitoring.append("Serum Electrolytes (Magnesium & Sodium): Maintain Mg2+ > 2.0 mEq/L to prevent Digoxin toxicity and QTc prolongation.")

        # Glycemic monitoring
        if has_drug("metformin") or has_drug("empagliflozin") or has_drug("dapagliflozin"):
            mandatory_monitoring.append("Blood Glucose & HbA1c: Monitor fasting glucose and HbA1c quarterly; hold SGLT2i during AKI or contrast procedures.")

        return {
            "decisions": med_decisions,
            "immediate_dangers": immediate_dangers,
            "major_interactions": major_interactions,
            "mandatory_monitoring": mandatory_monitoring,
            "labs": labs
        }
