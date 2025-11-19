CREATE OR REPLACE table temp_vancomycin.population AS

WITH selected_patients_1 AS (
    SELECT DISTINCT ie.hadm_id
    FROM `mimiciv_icu.inputevents` AS ie
    JOIN `mimiciv_icu.icustays` AS icu
      ON ie.stay_id = icu.stay_id
    WHERE ie.itemid = 225798
      AND TIMESTAMP_DIFF(ie.starttime, icu.intime, HOUR) BETWEEN 0 AND 48  
),
age_filtered AS (
    SELECT DISTINCT subject_id  
    FROM `mimiciv_derived.age`
    WHERE age >= 18 
    AND age <= 80 
),
tumor_filter AS (
    SELECT DISTINCT subject_id, hadm_id
    FROM mimiciv_hosp.diagnoses_icd
    WHERE icd_code LIKE 'C%'  
),
first_icu AS (
    SELECT DISTINCT 
        subject_id, 
        hadm_id, 
        stay_id, 
        intime, 
        outtime,
        ROUND(TIMESTAMP_DIFF(outtime, intime, HOUR) / 24.0, 2) AS los  
    FROM (
        SELECT 
            subject_id, 
            hadm_id, 
            stay_id, 
            intime, 
            outtime,
            ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime ASC) AS icu_rank
        FROM `mimiciv_icu.icustays`
        WHERE TIMESTAMP_DIFF(outtime, intime, HOUR) >= 48  
    ) first_icu_stays
    WHERE icu_rank = 1
),
admission_info AS (
    SELECT DISTINCT subject_id, hadm_id, admittime, deathtime
    FROM mimiciv_hosp.admissions
),
mortality_info AS (
    SELECT subject_id, dod
    FROM mimiciv_hosp.patients
)


SELECT DISTINCT 
    f.subject_id,
    f.hadm_id,
    f.stay_id,
    m.dod,
    ad.admittime,
    ad.deathtime,
    f.intime,
    f.outtime,
    f.los
FROM  first_icu f 
JOIN selected_patients_1 s1 ON f.hadm_id =s1.hadm_id
JOIN age_filtered a ON f.subject_id = a.subject_id
LEFT JOIN tumor_filter t ON f.subject_id = t.subject_id
JOIN admission_info ad ON f.hadm_id = ad.hadm_id
LEFT JOIN mortality_info m ON f.subject_id = m.subject_id
WHERE t.subject_id IS NULL
;

CREATE OR REPLACE table temp_vancomycin.target AS

WITH vanco_admin AS (
  SELECT
    v.hadm_id,
    MIN(starttime) AS vanco_time
  FROM temp_vancomycin.population v
  join `mimiciv_icu.inputevents` ie
  on v.hadm_id = ie.hadm_id 
  WHERE itemid = 225798
  GROUP BY v.hadm_id
),

baseline_creatinine AS (
  SELECT
    va.hadm_id,
    MAX(le.charttime) AS baseline_time,
    ANY_VALUE(le.valuenum) AS baseline_value
  FROM vanco_admin va
  JOIN `mimiciv_hosp.labevents` le
    ON va.hadm_id = le.hadm_id
  WHERE le.itemid = 50912  -- Creatinine
    AND le.valuenum IS NOT NULL
    AND le.charttime < va.vanco_time
  GROUP BY va.hadm_id
),

followup_creatinine AS (
  SELECT
    va.hadm_id,
    le.charttime,
    le.valuenum,
    TIMESTAMP_DIFF(le.charttime, va.vanco_time, HOUR) AS hour_diff
  FROM vanco_admin va
  JOIN `mimiciv_hosp.labevents` le
    ON va.hadm_id = le.hadm_id
  WHERE le.itemid = 50912
    AND le.valuenum IS NOT NULL
    AND le.charttime BETWEEN va.vanco_time AND TIMESTAMP_ADD(va.vanco_time, INTERVAL 7 DAY)
),

aki_flagged AS (
  SELECT
    fc.hadm_id,
    MAX(
      CASE
        WHEN fc.valuenum > 1.5 * bc.baseline_value THEN 1
        WHEN fc.hour_diff <= 48 AND fc.valuenum > bc.baseline_value + 0.3 THEN 1
        ELSE 0
      END
    ) AS aki_label
  FROM followup_creatinine fc
  JOIN baseline_creatinine bc
    ON fc.hadm_id = bc.hadm_id
  GROUP BY fc.hadm_id
)

SELECT
  va.hadm_id,
  va.vanco_time,
  COALESCE(af.aki_label, 0) AS label
FROM vanco_admin va
LEFT JOIN aki_flagged af
  ON va.hadm_id = af.hadm_id

--chartevents
CREATE OR REPLACE table temp_vancomycin.chartevents_avg AS
WITH selected_patients AS (
    SELECT DISTINCT hadm_id, intime 
    FROM `temp_vancomycin.population`
),
top_labels AS (
    SELECT
        di.label
    FROM `mimiciv_icu.chartevents` ce
    JOIN selected_patients sp ON ce.hadm_id = sp.hadm_id
    JOIN `mimiciv_icu.d_items` di ON ce.itemid = di.itemid
    WHERE ce.valuenum IS NOT NULL
    AND DATETIME_DIFF(ce.charttime, sp.intime, HOUR) <= 48
    GROUP BY di.label
    ORDER BY COUNT(distinct sp.hadm_id) DESC
    LIMIT 200
)

SELECT
    ce.hadm_id,
    di.label AS activity,
    avg(ce.valuenum) value
FROM `mimiciv_icu.chartevents` ce
JOIN selected_patients sp ON ce.hadm_id = sp.hadm_id
JOIN `mimiciv_icu.d_items` di ON ce.itemid = di.itemid
JOIN top_labels tl ON di.label = tl.label
WHERE DATETIME_DIFF(ce.charttime, sp.intime, HOUR) <= 48
group by ce.hadm_id, di.label
;

--procedureevents
CREATE OR REPLACE table temp_vancomycin.procedureevents AS
WITH selected_patients AS (
    SELECT DISTINCT hadm_id, intime 
    FROM `temp_vancomycin.population`
),
procedure_usage AS (
    SELECT 
        di.label,
        pe.hadm_id 
    FROM selected_patients sp 
    JOIN `mimiciv_icu.procedureevents` pe ON sp.hadm_id = pe.hadm_id 
    JOIN `mimiciv_icu.d_items` di ON pe.itemid = di.itemid
    where DATETIME_DIFF(pe.starttime, sp.intime, HOUR) <= 48
),
procedure_filter AS (
    SELECT 
        label,
        count(distinct hadm_id) hadm_cnt
    FROM procedure_usage pu
    group by label
),
filtered_labels AS (
  SELECT 
    label
  FROM procedure_filter
  where hadm_cnt >= 100
),
all_combinations AS (
  SELECT 
    sp.hadm_id,
    fl.label
  FROM selected_patients sp
  CROSS JOIN filtered_labels fl
),
flagged AS (
  SELECT 
    ac.hadm_id,
    ac.label,
    CASE WHEN pe.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS flag
  FROM all_combinations ac
  LEFT JOIN procedure_usage pe
    ON ac.hadm_id = pe.hadm_id AND ac.label = pe.label
)

SELECT hadm_id, label as activity, flag as value 
FROM flagged
ORDER BY label, hadm_id;

--labevents
CREATE OR REPLACE table temp_vancomycin.labevents_avg AS
WITH selected_patients AS (
    SELECT DISTINCT hadm_id, intime 
    FROM `temp_vancomycin.population`
),
top_labels AS (
    SELECT
        di.label
    FROM `mimiciv_hosp.labevents` le
    JOIN selected_patients sp ON le.hadm_id = sp.hadm_id
    JOIN `mimiciv_hosp.d_labitems` di ON le.itemid = di.itemid
    WHERE le.valuenum IS NOT NULL
    AND DATETIME_DIFF(le.charttime, sp.intime, HOUR) <= 48
    GROUP BY di.label
    ORDER BY COUNT(distinct sp.hadm_id) DESC
    LIMIT 200
)

SELECT
    le.hadm_id,
    di.label AS activity,
    avg(le.valuenum) value
FROM `mimiciv_hosp.labevents` le
JOIN selected_patients sp ON le.hadm_id = sp.hadm_id
JOIN `mimiciv_hosp.d_labitems` di ON le.itemid = di.itemid
JOIN top_labels tl ON di.label = tl.label
WHERE DATETIME_DIFF(le.charttime, sp.intime, HOUR) <= 48
group by le.hadm_id, di.label

;

--insurance
CREATE OR REPLACE table temp_vancomycin.insurance AS

SELECT 
    pop.hadm_id,
    'insurance' AS activity, 
    if(insurance='Medicaid', 1, 0) as value
FROM `temp_vancomycin.target` pop
JOIN `mimiciv_hosp.admissions` adm
    ON pop.hadm_id = adm.hadm_id
;
--age
CREATE OR REPLACE table temp_vancomycin.age AS

SELECT 
    pop.hadm_id,
    'age' AS activity, 
    adm.age as value
FROM `temp_vancomycin.population` pop
JOIN `mimiciv_derived.age` adm
    ON pop.hadm_id = adm.hadm_id

;
--ED duration
CREATE OR REPLACE table temp_vancomycin.ed_duration AS

SELECT 
  pop.hadm_id,
  'ED duration' AS activity,        
  IFNULL(ROUND(TIMESTAMP_DIFF(edouttime, edregtime, MINUTE) / 60.0, 2),0) AS value
FROM `temp_vancomycin.population` pop
JOIN mimiciv_hosp.admissions adm 
ON pop.hadm_id = adm.hadm_id
;
--apsiii
CREATE OR REPLACE table temp_vancomycin.apsiii AS

SELECT 
    pop.hadm_id,
    'apsiii' AS activity, 
    adm.apsiii as value
FROM `temp_vancomycin.population` pop
JOIN `mimiciv_derived.apsiii` adm
    ON pop.hadm_id = adm.hadm_id

;

--charlson
CREATE OR REPLACE table temp_vancomycin.charlson AS
SELECT pop.hadm_id, 'charlson_comorbidity_index' as activity, charlson_comorbidity_index as value
FROM temp_vancomycin.population pop
JOIN mimiciv_derived.charlson ch 
on pop.hadm_id= ch.hadm_id
;

--chart & procedure & lab & drug selected
CREATE OR REPLACE table temp_vancomycin.chartevents_selected AS
WITH selected_patients AS (
    SELECT DISTINCT hadm_id, admittime, intime, outtime
    FROM `temp_vancomycin.population`
)

select 
ce.hadm_id
, label as activity
, charttime as ts
,'Chart Events' as event_type
, valuenum as value
FROM `mimiciv_icu.chartevents` ce
JOIN selected_patients sp
    ON ce.hadm_id = sp.hadm_id
JOIN `mimiciv_icu.d_items` di
    ON ce.itemid = di.itemid
where DATETIME_DIFF(ce.charttime, sp.intime, HOUR) <= 48
and label in ('Richmond-RAS Scale',
 'Total Bilirubin',
 'Arterial Base Excess',
 'AST',
 'Braden Mobility',
 'Mean Airway Pressure')
and charttime >= admittime
;

CREATE OR REPLACE table temp_vancomycin.procedureevents_selected AS
select * from temp_vancomycin.procedureevents
where activity in ('Arterial Line')
;

CREATE OR REPLACE table temp_vancomycin.labevents_selected AS
WITH selected_patients AS (
    SELECT DISTINCT hadm_id, admittime, intime, outtime
    FROM `temp_vancomycin.population`
)

select 
le.hadm_id
, label as activity
, charttime as ts
,'Lab Events' as event_type
, valuenum as value
FROM `mimiciv_hosp.labevents` le
JOIN selected_patients sp 
    ON le.hadm_id = sp.hadm_id
JOIN `mimiciv_hosp.d_labitems` di 
    ON le.itemid = di.itemid
WHERE DATETIME_DIFF(le.charttime, sp.intime, HOUR) <= 48
and label in (
'Phosphate',
 'Anion Gap',
 'Magnesium',
 'Lactate',
 'PTT',
 'Platelet Count',
 'White Blood Cells',
 'Glucose')
and charttime >= admittime
;

\begin{tabular}{llllllll}
\toprule
Model & AUROC (95% CI) & Accuracy & F1-score & Sensitivity & Specificity & PPV & NPV \\
\midrule
CatBoost & 0.818 (0.801--0.834) & 0.714 & 0.605 & 0.800 & 0.681 & 0.486 & 0.900 \\
LightGBM & 0.806 (0.791--0.825) & 0.690 & 0.587 & 0.801 & 0.648 & 0.462 & 0.896 \\
XGBoost & 0.802 (0.782--0.816) & 0.677 & 0.576 & 0.800 & 0.631 & 0.450 & 0.893 \\
LogisticRegression & 0.804 (0.787--0.821) & 0.694 & 0.589 & 0.800 & 0.653 & 0.466 & 0.897 \\
NaiveBayes & 0.782 (0.764--0.801) & 0.647 & 0.554 & 0.800 & 0.589 & 0.423 & 0.886 \\
NeuralNet & 0.748 (0.728--0.767) & 0.596 & 0.521 & 0.800 & 0.519 & 0.386 & 0.873 \\
\bottomrule
\end{tabular}


\begin{tabular}{llll}
\toprule
Feature & Train Mean(SD) & Test Mean(SD) & P-value \\ \hline
\midrule
Phosphate & 3.61 (1.19) & 3.62 (1.20) & 0.555 \\ \hline
apsiii & 51.99 (22.52) & 51.63 (22.05) & 0.456 \\ \hline
Magnesium & 2.09 (0.30) & 2.09 (0.30) & 0.958 \\ \hline
Lactate & 2.20 (1.46) & 2.19 (1.41) & 0.654 \\ \hline
PTT & 40.05 (16.09) & 40.66 (16.81) & 0.089 \\ \hline
Anion Gap & 14.17 (3.59) & 14.06 (3.47) & 0.154 \\ \hline
Platelet Count & 197.33 (108.19) & 196.41 (107.81) & 0.690 \\ \hline
Arterial Base Excess & -1.33 (3.72) & 220.60 (6836.39) & 0.071 \\ \hline
Richmond-RAS Scale & -1.31 (1.35) & -1.31 (1.39) & 0.923 \\ \hline
White Blood Cells & 13.03 (9.21) & 12.63 (7.63) & 0.023 \\ \hline
Glucose & 144.82 (49.59) & 145.62 (48.87) & 0.447 \\ \hline
Mean Airway Pressure & 10.50 (3.28) & 10.52 (3.29) & 0.821 \\ \hline
Total Bilirubin & 2.36 (4.23) & 83.24 (4499.68) & 0.318 \\ \hline
AST & 319.67 (1000.05) & 362.27 (4556.91) & 0.607 \\ \hline
age & 61.27 (14.28) & 61.16 (14.31) & 0.701 \\ \hline
Braden Mobility & 2.39 (0.59) & 2.40 (0.59) & 0.580 \\ \hline
ED duration & 3.47 (4.60) & 3.42 (4.27) & 0.582 \\ \hline
charlson\_comorbidity\_index & 4.61 (2.76) & 4.66 (2.81) & 0.473 \\ \hline
Arterial Line & 0.61 (0.49) & 0.60 (0.49) & 0.219 \\ \hline
\bottomrule
\end{tabular}

\begin{tabular}{llll}
\toprule
Feature & Group 0 Mean(SD) & Group 1 Mean(SD) & P-value \\ \hline
\midrule
Phosphate & 3.40 (1.07) & 4.13 (1.31) & < 0.001 \\ \hline
apsiii & 48.66 (21.05) & 60.44 (23.89) & < 0.001 \\ \hline
Magnesium & 2.06 (0.28) & 2.16 (0.32) & < 0.001 \\ \hline
Lactate & 2.05 (1.26) & 2.58 (1.83) & < 0.001 \\ \hline
PTT & 38.65 (15.22) & 43.62 (17.64) & < 0.001 \\ \hline
Anion Gap & 13.75 (3.34) & 15.23 (3.96) & < 0.001 \\ \hline
Platelet Count & 202.85 (106.86) & 183.31 (110.30) & < 0.001 \\ \hline
Arterial Base Excess & -0.99 (3.57) & -2.21 (3.96) & < 0.001 \\ \hline
Richmond-RAS Scale & -1.17 (1.26) & -1.65 (1.50) & < 0.001 \\ \hline
White Blood Cells & 12.83 (9.72) & 13.52 (7.72) & 0.001 \\ \hline
Glucose & 142.96 (48.24) & 149.55 (52.59) & < 0.001 \\ \hline
Mean Airway Pressure & 10.24 (3.07) & 11.17 (3.69) & < 0.001 \\ \hline
Total Bilirubin & 1.99 (3.15) & 3.28 (6.08) & < 0.001 \\ \hline
AST & 250.16 (758.82) & 496.48 (1427.11) & < 0.001 \\ \hline
age & 60.80 (14.53) & 62.47 (13.55) & < 0.001 \\ \hline
Braden Mobility & 2.44 (0.58) & 2.25 (0.59) & < 0.001 \\ \hline
ED duration & 3.51 (4.09) & 3.36 (5.68) & 0.263 \\ \hline
charlson\_comorbidity\_index & 4.37 (2.72) & 5.24 (2.75) & < 0.001 \\ \hline
Arterial Line & 0.57 (0.50) & 0.71 (0.45) & < 0.001 \\ \hline
\bottomrule
\end{tabular}