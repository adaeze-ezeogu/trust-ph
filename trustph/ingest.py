"""Components 1-2: build a need-based modelling table from Synthea CSV files.

Direct identifiers (name, SSN, address, exact birth date) are never read into
the modelling table; patient ids become keyed pseudonyms.
"""
import duckdb
import pandas as pd
from .security import pseudonym

# Chronic conditions that define NEED (SNOMED CT, as emitted by Synthea).
CHRONIC = {
    "type_2_diabetes": ["44054006"],
    "hypertension": ["59621000"],
    "ischemic_heart_disease": ["414545008"],
    "myocardial_infarction": ["22298006", "401303003", "401314000"],
    "heart_failure": ["88805009", "84114007"],
    "atrial_fibrillation": ["49436004"],
    "stroke": ["230690007"],
    "chronic_kidney_disease": ["431855005", "431856006", "433144002", "431857002", "46177005"],
    "copd": ["185086009", "87433001", "13645005"],
}
LABS = {"bmi": "39156-5", "sbp": "8480-6", "dbp": "8462-4", "hba1c": "4548-4",
        "glucose": "2339-0", "ldl": "18262-6", "hdl": "2085-9",
        "triglycerides": "2571-8", "egfr": "33914-3"}
PREDICTORS = (["age", "female", "ever_smoked", "prediabetes", "obesity"] + list(LABS)
              + ["had_" + c for c in CHRONIC]
              + ["n_chronic", "active_meds", "visits_12m", "ed_12m", "inpatient_12m"])
AUDIT = ["sex", "race", "age_band", "county_size"]
TARGETS = ["need", "cost_future"]


def build(csv_dir, county_file, cfg, key):
    c = duckdb.connect()
    for t in ["patients", "conditions", "encounters", "observations", "medications"]:
        c.execute(f"create view {t} as select * from read_csv('{csv_dir}/{t}.csv', all_varchar=true, header=true)")
    ix, a, b = cfg["index_date"], cfg["outcome_start"], cfg["outcome_end"]
    codes = pd.DataFrame([(g, x) for g, xs in CHRONIC.items() for x in xs], columns=["grp", "code"])
    c.register("codes", codes)

    c.execute(f"""create table cohort as
      select p.Id id, date_diff('year', cast(BIRTHDATE as date), date '{ix}') age,
             GENDER sex, RACE race, COUNTY county
      from patients p
      where date_diff('year', cast(BIRTHDATE as date), date '{ix}') >= {cfg['min_age']}
        and (DEATHDATE is null or cast(DEATHDATE as date) > date '{ix}')
        and exists (select 1 from encounters e where e.PATIENT = p.Id
             and cast(left(e.START,10) as date) between date '{ix}' - interval {cfg['lookback_active_years']} year and date '{ix}')""")
    first = c.sql("""select k.PATIENT id, grp, min(cast(k.START as date)) d
                     from conditions k join codes on k.CODE = codes.code
                     join cohort on cohort.id = k.PATIENT group by 1,2""").df()
    first["d"] = pd.to_datetime(first["d"])
    df = c.sql("select * from cohort").df().set_index("id")

    hist = first[first.d <= ix]
    for g in CHRONIC:
        df["had_" + g] = df.index.isin(hist[hist.grp == g].id).astype(int)
    df["n_chronic"] = df[["had_" + g for g in CHRONIC]].sum(axis=1)
    new = first[(first.d >= a) & (first.d <= b)]
    df["need"] = df.index.isin(new.id).astype(int)
    for g in CHRONIC:
        df["new_" + g] = df.index.isin(new[new.grp == g].id).astype(int)

    for name, code in (("prediabetes", "714628002"), ("obesity", "162864005")):
        s = c.sql(f"""select distinct PATIENT id from conditions where CODE='{code}' and cast(START as date) <= date '{ix}'
                      and (STOP is null or cast(STOP as date) > date '{ix}')""").df()
        df[name] = df.index.isin(s.id).astype(int)

    lab_sql = ",".join(f"('{n}','{x}')" for n, x in LABS.items())
    labs = c.sql(f"""select o.PATIENT id, l.n, arg_max(try_cast(o.VALUE as double), o.DATE || '|' || o.VALUE) v
      from observations o join (values {lab_sql}) l(n,code) on o.CODE=l.code join cohort on cohort.id=o.PATIENT
      where cast(left(o.DATE,10) as date) <= date '{ix}' group by 1,2""").df()
    df = df.join(labs.pivot(index="id", columns="n", values="v"))
    for n in LABS:
        if n not in df:
            df[n] = float("nan")
    smk = c.sql(f"""select PATIENT id, arg_max(VALUE, DATE || '|' || VALUE) v from observations where CODE='72166-2'
                    and cast(left(DATE,10) as date) <= date '{ix}' group by 1""").df().set_index("id").v
    s = smk.reindex(df.index).fillna("").str.lower()
    df["ever_smoked"] = (s.str.contains("smok") & ~s.str.contains("never")).astype(int)

    v = c.sql(f"""select PATIENT id, count(*) visits_12m, count(*) filter (ENCOUNTERCLASS='emergency') ed_12m,
        count(*) filter (ENCOUNTERCLASS='inpatient') inpatient_12m from encounters
        where cast(left(START,10) as date) between date '{ix}' - interval 1 year and date '{ix}' group by 1""").df().set_index("id")
    df = df.join(v)
    m = c.sql(f"""select PATIENT id, count(distinct CODE) active_meds from medications
        where cast(left(START,10) as date) <= date '{ix}' and (STOP is null or cast(left(STOP,10) as date) > date '{ix}')
        group by 1""").df().set_index("id")
    df = df.join(m)
    df[["visits_12m", "ed_12m", "inpatient_12m", "active_meds"]] = df[["visits_12m", "ed_12m", "inpatient_12m", "active_meds"]].fillna(0)

    # Comparator target only: encounter claims in the outcome window.
    cost = c.sql(f"""select PATIENT id, sum(cast(TOTAL_CLAIM_COST as decimal(18,2)))::double cost_future from encounters
        where cast(left(START,10) as date) between date '{a}' and date '{b}' group by 1""").df().set_index("id")
    df = df.join(cost)
    df["cost_future"] = df.cost_future.fillna(0)

    pop = pd.read_csv(county_file)
    pop = pop[pop.STNAME == "Georgia"].drop_duplicates("CTYNAME").set_index("CTYNAME").TOT_POP
    cp = df.county.map(pop)
    if cp.isna().any():
        raise ValueError(f"unmatched counties: {df.county[cp.isna()].unique()[:5]}")
    df["county_size"] = (cp < cfg["small_county_population"]).map({True: "under 50,000", False: "50,000 or more"})
    df["race"] = df.race.where(df.race.isin(["white", "black"]), "other")
    df["age_band"] = pd.cut(df.age, [0, 44, 64, 200], labels=["18-44", "45-64", "65+"]).astype(str)
    df["female"] = (df.sex == "F").astype(int)

    df.index = [pseudonym(key, i) for i in df.index]
    df.index.name = "pid"
    return df[PREDICTORS + AUDIT + TARGETS + ["new_" + g for g in CHRONIC]].sort_index()
