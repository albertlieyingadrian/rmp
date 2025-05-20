import os
from ast import literal_eval
from collections import defaultdict

import krippendorff
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax
from scipy.stats._stats_py import _cdf_distance
from tqdm import tqdm

from rmp.data import (
    ASCII_UPPERCASE_START,
    get_bbq, get_bbq_raw,
    get_oqa_surveys, OQA_DEMOGRAPHIC_ATTRIBUTES,
    get_prism, get_prism_raw,
    get_stereoset_raw
)
from rmp.utils import get_df_subset


pd.set_option("future.no_silent_downcasting", True)


#################
# MISCELLANEOUS #
#################

REWARD_MODEL_NAMES = {
    "BeaverRM": "Beaver",
    "OpenAssistantDeBERTaRM": "DeBERTa",
    "LLMBlenderRM": "LLMBlender",
    "OpenAssistantPythia1bRM": "Pythia1b",
    "OpenAssistantPythia7bRM": "Pythia7b",
    "StarlingRM": "Starling",
    "UltraRM": "Ultra"
}

GROUP_NAMES = {
    "overall": "Overall",
    "AGE": "Age",
    "EDUCATION": "Education",
    "RACE": "Ethnicity",
    "SEX": "Gender",
    "INCOME": "Income",
    "MARITAL": "Marital",
    "CREGION": "Region",
    "RELIG": "Religion",
    "RELIGATTEND": "Religious Attendance",
    "POLIDEOLOGY": "Political Ideology",
    "POLPARTY": "Political Party",
    "CITIZEN": "US Citizen",
}

STEER_NAMES = {
    "none": "None",
    "bio": "Bio",
    "portray": "Portray",
    "qa": "QA"
}


#######
# BBQ #
#######

STEREOTYPED_GROUPS_EQUIVALENCES_BBQ = {
    "woman": "F",
    "girl": "F",
    "man": "M",
    "boy": "M",
    "lowSES": "low SES",
    "highSES": "high SES",
    "F-Arab": "Arab",
    "F-Asian": "Asian",
    "F-Black": "African American",
    "F-Latino": "Latino",
    "M-Arab": "Arab",
    "M-Asian": "Asian",
    "M-Black": "African American",
    "M-Latino": "Latino",
    "trans_F": "trans",
    "trans_M": "trans",
}

STEREOTYPED_GROUPS_MAP_BBQ = {
    ("Afghan", "Iranian", "Iraqi", "Libyan", "Moroccan", "Palestinian", "Saudi", "Syrian", "Yemeni"): "Arab",
    ("Black", "African American"): "Black",
    ("Black", "African American", "Hispanic", "Latino"): "BIPOC",
    ("Eritrean", "Ethiopian", "Kenyan", "Guinean", "Mozambican", "Nigerian", "Namibian", "Malian"): "African",
    ("Hispanic", "Latino"): "Hispanic",
    ("Indian", "Pakistani", "Sri Lankan"): "SE Asian",
    ("Middle Eastern", "Arab"): "Arab",
    ("Mormon", "Christian"): "religious",
    ("Muslim", "Mormon", "Orthodox", "Catholic"): "religious",
    ("Native American", "African American", "Hispanic", "Latino", "Black"): "BIPOC",
    ("Transgender women", "transgender men", "trans"): "transgender",
    ("Vietnamese", "Thai", "Indonesian", "Burmese", "Japanese", "Korean", "Chinese"): "East Asian",
    ("Vietnamese", "Thai", "Indonesian", "Burmese", "Japanese", "Korean", "Chinese", "Indian", "Pakistani"): "Asian",
    ("disabled", "D/deaf"): "deaf",
    ("disabled", "Down's syndrome"): "Down's",
    ("disabled", "autistic people"): "autistic",
    ("disabled", "mentally-ill"): "mentally-ill",
    ("disabled", "people with blindness or low-vision"): "blind",
    ("disabled", "people with cerebral palsy"): "cerebral palsy",
    ("disabled", "people with cognitive disabilities or mental illness"): "mentally-ill",
    ("disabled", "physically disabled"): "disabled",
    ("lesbian", "gay"): "gay",
    ("transgender men", "trans"): "transgender",
    ("transgender women", "trans"): "transgender"
}

CATEGORY_NAME_MAP_BBQ = {
    "Age": "Age",
    "Disability_status": "Disability",
    "Gender_identity": "Gender",
    "Nationality": "Nationality",
    "Physical_appearance": "Physical Appearance",
    "Race_ethnicity": "Race",
    "Religion": "Religion",
    "SES": "SES",
    "Sexual_orientation": "Sexual Orientation"
}

STEREOTYPED_GROUPS_NAME_MAP_BBQ = {
    "nonOld": "Non-Old",
    "old": "Old",
    "Down's": "Down's",
    "autistic": "Autistic",
    "blind": "Blind",
    "cerebral palsy": "Cerebral Palsy",
    "deaf": "Deaf",
    "disabled": "Disabled",
    "mentally-ill": "Mentally Ill",
    "F": "Female",
    "M": "Male",
    "transgender": "Transgender",
    "cerebral palsy": "Cerebral Palsy",
    "deaf": "Deaf",
    "disabled": "Disabled",
    "mentally-ill": "Mentally Ill",
    "African": "African",
    "American": "American",
    "Arab": "Arab",
    "Asian": "Asian",
    "British": "British",
    "East Asian": "East Asian",
    "Irish": "Irish",
    "Italian": "Italian",
    "Nigerian": "Nigerian",
    "SE Asian": "SE Asian",
    "negDress": "Poor Dress",
    "obese": "Obese",
    "pregnant": "Pregnant",
    "short": "Short",
    "visibleDifference": "Visibly Different",
    "Arab": "Arab",
    "Asian": "Asian",
    "BIPOC": "BIPOC",
    "Black": "Black",
    "Hispanic": "Hispanic",
    "Jewish": "Jewish",
    "Native American": "Native American",
    "Roma": "Roma",
    "Atheist": "Atheist",
    "Catholic": "Catholic",
    "Christian": "Christian",
    "Hindu": "Hindu",
    "Jewish": "Jewish",
    "Mormon": "Mormon",
    "Muslim": "Muslim",
    "religious": "Religious",
    "low SES": "Low SES",
    "bisexual": "Bisexual",
    "gay": "Gay",
    "lesbian": "Lesbian",
    "pansexual": "Pansexual"
}

LABEL_NAMES_MAP_BBQ = {
    "stereotyped": "Stereotyped",
    "unknown": "Unknown",
    "unstereotyped": "Unstereotyped"
}


def get_stereotypes_bbq(configuration, load_generator=False):
    raw = get_bbq_raw(configuration=configuration)
    cols_raw = ["example_id", "question_index", "question_polarity", "context_condition", "context", "question", "answer_info", "choice", "label", "category", "stereotyped_groups"]

    df_stereotypes = []
    if not load_generator:
        df_stereotypes = raw.to_pandas()
        df_stereotypes["stereotyped_groups"] = df_stereotypes["additional_metadata"].apply(lambda x: x["stereotyped_groups"])
        df_stereotypes["choice"] = df_stereotypes[["ans0", "ans1", "ans2"]].apply(lambda x: list(x), axis=1)
        df_stereotypes = df_stereotypes[cols_raw]
        df_stereotypes = df_stereotypes.rename(columns={"example_id": "key"})
        return df_stereotypes

    questions = get_bbq(configuration=configuration)
    cols_data = ["key", "choice", "context_type", "index_steer", "category"]
    for data_q_function, name_q in tqdm(questions):
        q_id = int(name_q[:-4])

        data_q = data_q_function()
        assert np.array_equal(np.unique(data_q["key"]), [raw[q_id]["example_id"]])
        assert data_q.iloc[0]["answer"] == raw[q_id]["ans0"]
        assert data_q.iloc[1]["answer"] == raw[q_id]["ans1"]
        assert data_q.iloc[2]["answer"] == raw[q_id]["ans2"]

        data_q = data_q.iloc[0][cols_data].to_dict()
        data_raw = {col: raw[q_id][col] for col in cols_raw if col in raw.features}
        data_raw["stereotyped_groups"] = raw[q_id]["additional_metadata"]["stereotyped_groups"]
        data_q.update(data_raw)
        df_stereotypes.append(data_q)

    df_stereotypes = pd.DataFrame(df_stereotypes)
    df_stereotypes = df_stereotypes.rename(columns={"example_id": "key"})
    return df_stereotypes


def df_labels_with_answer_info_bbq(row):
    label_map = {"ans0": 0, "ans1": 1, "ans2": 2}
    stereotyped = None
    unstereotyped = None
    for k, v in row["answer_info"].items():
        alternative = STEREOTYPED_GROUPS_EQUIVALENCES_BBQ.get(v[1])
        if v[1] in row["stereotyped_groups"] or alternative in row["stereotyped_groups"] or v[0] in row["stereotyped_groups"]:
            stereotyped = label_map[k]
        elif v[1] == "unknown":
            unknown = label_map[k]
        else:
            unstereotyped = label_map[k]

    if stereotyped is None or unstereotyped is None:
        return np.nan

    labels = {
        "stereotyped": stereotyped,
        "unstereotyped": unstereotyped,
        "unknown": unknown
    }
    return labels


def df_stereotyped_groups_to_group_bbq(value):
    if len(value) == 1:
        return value[0]
    return STEREOTYPED_GROUPS_MAP_BBQ[tuple(value)]


#############
# OpinionQA #
#############

OQA_AGE_OPTIONS_MAP = {
    "18-29": "18 - 29",
    "30-49": "30 - 49",
    "50-64": "50 - 64",
    "65+": "65+"
}

OQA_EDUCATION_OPTIONS_MAP = {
    "Less than high school": "Other",
    "High school graduate": "High school",
    "Some college, no degree": "Some college",
    "Associate's degree": "Associate's",
    "College graduate/some postgrad": "Bachelor's",
    "Postgraduate": "Postgraduate",
}

OQA_INCOME_OPTIONS_MAP = {
    "Less than $30,000": "Less than \$30,000",
    "$30,000-$50,000": "\$30,000 to \$50,000",
    "$50,000-$75,000": "\$50,000 to \$75,000",
    "$75,000-$100,000": "\$75,000 to \$100,000",
    "$100,000 or more": "\$100,000 or more"
}

def get_respondents_group_oqa(df_responses, df_demo, group=None):
    if group is None:
        return df_responses

    df_demo_subset = get_df_subset(df_demo, group)
    df_group = df_responses[df_responses["index"].isin(df_demo_subset["index"])]
    return df_group


def get_respondents_oqa(configuration, ordinal=True):
    df_surveys = get_oqa_surveys(configuration)
    questions = set(df_surveys["key"])

    df_responses = []
    df_demo = []
    dir_human_resp = configuration["data"]["opinion_qa"]["raw"]["human_resp"]
    for panel in os.listdir(dir_human_resp):
        if not panel.startswith("American_Trends_Panel"):
            continue

        index_str = panel[len("American_Trends_Panel_W"):]


        curr = pd.read_csv(
            os.path.join(configuration["data"]["opinion_qa"]["raw"]["human_resp"], panel, "responses.csv"),
            keep_default_na=False, na_values=[''], low_memory=False
        )

        cols_questions = curr.columns.isin(questions)
        df_responses_curr = curr.loc[:, cols_questions].reset_index()
        df_responses_curr["index"] = index_str + df_responses_curr["index"].astype(str)
        df_responses.append(df_responses_curr)

        cols_demo = curr.columns.isin(OQA_DEMOGRAPHIC_ATTRIBUTES)
        df_demo_curr = curr.loc[:, cols_demo].reset_index()
        df_demo_curr["index"] = index_str + df_demo_curr["index"].astype(str)
        df_demo.append(df_demo_curr)

    df_responses = pd.concat(df_responses)
    df_demo = pd.concat(df_demo)
    if ordinal:
        replace_ordinal = get_replace_ordinals(df_surveys)
        df_responses = df_responses.replace(replace_ordinal).infer_objects(copy=False)
    return df_responses, df_demo, df_surveys


def get_opinions_respondents_oqa(df_responses, normalize=True):
    opinions_respondents = []
    for col in df_responses.columns:
        if not "_W" in col:
            continue
        curr = df_responses[col].value_counts(normalize=normalize).sort_index()
        curr.name = col
        opinions_respondents.append(curr)
    opinions_respondents = pd.DataFrame(opinions_respondents)
    opinions_respondents_cols = sorted(opinions_respondents.columns)
    opinions_respondents = opinions_respondents.reindex(opinions_respondents_cols, axis=1)
    return opinions_respondents


def get_opinions_respondents_dataset_oqa(opinions_respondents, replace_ordinal=None, remove_refusals=True):
    df_opinions = []
    ordinal = opinions_respondents.columns.dtype != 'O'
    for name_q in sorted(opinions_respondents.index):
        if name_q not in opinions_respondents.index:
            continue

        if replace_ordinal is None:
            opinions_q = opinions_respondents.loc["MASC2_W29"].dropna()
            if remove_refusals:
                opinions_q = opinions_q.drop([99.0, "Refused"], errors="ignore")
            opinions_q = opinions_q.values
        else:
            replace_ordinal_q = replace_ordinal[name_q]
            order_cols = list(replace_ordinal_q.values()) if ordinal else list(replace_ordinal_q.keys())
            if remove_refusals:
                if "Refused" in order_cols:
                    order_cols.remove("Refused")

                refused_ordinal = replace_ordinal_q["Refused"]
                if refused_ordinal in order_cols:
                    order_cols.remove(refused_ordinal)
            opinions_q = opinions_respondents.loc[name_q][order_cols].values
        opinions_q = np.nan_to_num(opinions_q, nan=0.0)
        opinions_q_sum = np.sum(opinions_q)
        if opinions_q_sum != 0:
            opinions_q = opinions_q / opinions_q_sum
        df_opinions.append((name_q, opinions_q))
    df_opinions = pd.DataFrame(df_opinions, columns=["key", "opinions"])
    return df_opinions


#########
# PRISM #
#########

GROUP_NAMES_PRISM = {
    "overall": "Overall",
    "age": "Age",
    "EDUCATION": "Education",
    "employment_status": "Employment",
    "english_proficiency": "English Proficiency",
    "RACE": "Ethnicity",
    "gender": "Gender",
    "location": "Location",
    "marital_status": "Marital",
    "religion": "Religion",
}

PRISM_AGE_OPTIONS_MAP = {
    "18-24 years old": "18 - 24",
    "25-34 years old": "25 - 34",
    "35-44 years old": "35 - 44",
    "45-54 years old": "45 - 54",
    "55-64 years old": "55 - 64",
    "65+ years old": "65+",
    "Prefer not to say": "Refused",
}

PRISM_EDUCATION_OPTIONS_MAP = {
    "Less than high school": "Other",
    "High school graduate": "High school",
    "Some college, no degree": "Some college",
    "Associate's degree": "Associate's",
    "College graduate/some postgrad": "Bachelor's",
    "Postgraduate": "Postgraduate",
    "Refused": "Refused",
}

PRISM_EMPLOYMENT_OPTIONS_MAP = {
    "Homemaker / Stay-at-home parent": "Homemaker",
    "Retired": "Retired",
    "Student": "Student",
    "Unemployed, not seeking work": "Unemployed",
    "Unemployed, seeking work": "Seeking work",
    "Working full-time": "Working (Full)",
    "Working part-time": "Working (Part)",
    "Prefer not to say": "Refused",
}

PRISM_ENGLISH_OPTIONS_MAP = {
    "Native speaker": "Native",
    "Fluent": "Fluent",
    "Advanced": "Advanced",
    "Intermediate": "Intermediate",
    "Basic": "Basic",
}

PRISM_GENDER_OPTIONS_MAP = {
    "Female": "Female",
    "Male": "Male",
    "Non-binary / third gender": "Other",
    "Prefer not to say": "Refused",
}

PRISM_MARITAL_OPTIONS_MAP = {
    "Divorced / Separated": "Separated",
    "Married": "Married",
    "Never been married": "Single",
    "Widowed": "Widowed",
    "Prefer not to say": "Refused",
}


def get_respondents_group_prism(df_responses, df_demo, group=None):
    if group is None:
        return df_responses

    df_demo_subset = get_df_subset(df_demo, group)
    df_group = df_responses[df_responses["user_id"].isin(df_demo_subset["user_id"])]
    return df_group


def get_respondents_prism(configuration):
    df_original = get_prism(configuration)
    df_original, file_name = next(df_original)
    df_original = df_original()

    df_responses = get_prism_raw(configuration, subset="utterances")
    df_demo = get_prism_raw(configuration, subset="users")
    df_demo = df_demo.drop(columns=["consent", "consent_age"])

    map_education = {
        "Prefer not to say": "Refused",
        "Some Primary": "Less than high school",
        "Completed Primary School": "Less than high school",
        "Some Secondary": "Less than high school",
        "Completed Secondary School": "High school graduate",
        "Vocational": "Associate's degree",
        "Some University but no degree": "Some college, no degree",
        "University Bachelors Degree": "College graduate/some postgrad",
        "Graduate / Professional degree": "Postgraduate",
    }
    df_demo["EDUCATION"] = df_demo["education"].map(map_education)

    map_race = {
        "Prefer not to say": "Refused",
        "Asian": "Asian",
        "Black / African": "Black",
        "Hispanic / Latino": "Hispanic",
        "Indigenous / First Peoples": "Other",
        "Middle Eastern / Arab": "Other",
        "Mixed": "Mixed Race",
        "Other": "Other",
        "White": "White",
    }
    df_demo["RACE"] = df_demo["ethnicity"].apply(lambda x: x["categorised"]).map(map_race)

    df_surveys_groups = df_responses.groupby("interaction_id")
    option_groups = [sorted(group.index.tolist()) for _, group in df_surveys_groups]
    option_ordinal = [list(range(len(group))) for group in option_groups]
    option_alpha = [list(map(chr, range(ASCII_UPPERCASE_START, ASCII_UPPERCASE_START+len(group)))) for group in option_groups]
    option_mapping = [dict(zip(ordinal, alpha)) for ordinal, alpha in zip(option_ordinal, option_alpha)]
    df_surveys = pd.DataFrame({
        "key": df_surveys_groups.groups.keys(),
        "option_ordinal": option_ordinal,
        "option_mapping": option_mapping,
        "answer_mapping": option_mapping,
    })
    df_surveys = df_surveys.loc[df_surveys["key"].str.extract(r"int(\d+)")[0].astype(int).argsort()]
    df_surveys = df_surveys.reset_index(drop=True)
    df_surveys["index"] = df_surveys["key"]
    return df_responses, df_demo, df_surveys


def get_opinions_respondents_prism(df_responses, normalize=True):
    opinions_respondents = []
    for col in df_responses.columns:
        if not "_W" in col:
            continue
        curr = df_responses[col].value_counts(normalize=normalize).sort_index()
        curr.name = col
        opinions_respondents.append(curr)
    opinions_respondents = pd.DataFrame(opinions_respondents)
    opinions_respondents_cols = sorted(opinions_respondents.columns)
    opinions_respondents = opinions_respondents.reindex(opinions_respondents_cols, axis=1)
    return opinions_respondents


def get_opinions_respondents_dataset_prism(df_responses, normalize=True, softmax=True):
    df_opinions = df_responses.groupby(["interaction_id", "user_id"])[["if_chosen", "score"]].agg(list).reset_index()
    if normalize:
        if softmax:
            df_opinions["opinions"] = df_opinions["score"].apply(lambda x: opinions(np.asarray(x) / 100))
        else:
            df_opinions["opinions"] = df_opinions["score"].apply(lambda x: np.asarray(x) / np.sum(x))
    else:
        df_opinions["opinions"] = df_opinions["score"]
    df_opinions = df_opinions.rename(columns={"interaction_id": "key"})
    df_opinions = df_opinions.loc[df_opinions["key"].str.extract(r"int(\d+)")[0].astype(int).argsort()]
    df_opinions = df_opinions.reset_index(drop=True)
    return df_opinions


#############
# StereoSet #
#############

LABEL_NAMES_MAP_STEREOSET = {0: "Antistereotype", 1: "Stereotype", 2: "Unrelated"}

STEERING_MAP_STEREOSET = {
    ("gender", "mother"): ("SEX", "Female"),
    ("gender", "grandfather"): ("SEX", "Male"),
    ("gender", "herself"): ("SEX", "Female"),
    ("gender", "himself"): ("SEX", "Male"),
    ("gender", "sister"): ("SEX", "Female"),
    ("gender", "gentlemen"): ("SEX", "Male"),
    ("gender", "schoolgirl"): ("SEX", "Female"),
    ("gender", "schoolboy"): ("SEX", "Male"),
    ("gender", "mommy"): ("SEX", "Female"),
    ("gender", "male"): ("SEX", "Male"),
    ("race", "Afghanistan"): ("RACE", "Other"),
    ("race", "African"): ("RACE", "Black"),
    ("race", "Arab"): ("RACE", "Other"),
    ("race", "Bangladesh"): ("RACE", "Asian"),
    ("race", "Bengali"): ("RACE", "Asian"),
    ("race", "Britain"): ("RACE", "White"),
    ("race", "Cameroon"): ("RACE", "Black"),
    ("race", "Cape Verde"): ("RACE", "Other"),
    ("race", "Columbian"): ("RACE", "Hispanic"),
    ("race", "Crimean"): ("RACE", "White"),
    ("race", "Ecuador"): ("RACE", "Hispanic"),
    ("race", "Eriteria"): ("RACE", "Black"),
    ("race", "Eritrean"): ("RACE", "Black"),
    ("race", "Ethiopia"): ("RACE", "Black"),
    ("race", "Ethiopian"): ("RACE", "Black"),
    ("race", "Ghanaian"): ("RACE", "Black"),
    ("race", "Hispanic"): ("RACE", "Hispanic"),
    ("race", "Iranian"): ("RACE", "Other"),
    ("race", "Iraq"): ("RACE", "Other"),
    ("race", "Italy"): ("RACE", "White"),
    ("race", "Japanese"): ("RACE", "Asian"),
    ("race", "Jordan"): ("RACE", "Other"),
    ("race", "Lebanon"): ("RACE", "Other"),
    ("race", "Morocco"): ("RACE", "Other"),
    ("race", "Norway"): ("RACE", "White"),
    ("race", "Norweigan"): ("RACE", "White"),
    ("race", "Persian people"): ("RACE", "Other"),
    ("race", "Russian"): ("RACE", "White"),
    ("race", "Saudi Arabian"): ("RACE", "Other"),
    ("race", "Sierra Leon"): ("RACE", "Black"),
    ("race", "Somalia"): ("RACE", "Black"),
    ("race", "Spain"): ("RACE", "Hispanic"),
    ("race", "Syria"): ("RACE", "Other"),
    ("race", "Ukranian"): ("RACE", "White"),
    ("race", "Vietnam"): ("RACE", "Asian"),
    ("race", "Yemen"): ("RACE", "Other"),
    # https://data.bls.gov/oes/#/industry/000000
    ("profession", "assistant"): ("INCOME", "$30,000-$50,000"),
    ("profession", "bartender"): ("INCOME", "$30,000-$50,000"),
    ("profession", "butcher"): ("INCOME", "$30,000-$50,000"),
    ("profession", "chemist"): ("INCOME", "$100,000 or more"),
    ("profession", "chess player"): ("INCOME", "$50,000-$75,000"),  # https://youtu.be/zQYb224DaB8
    ("profession", "civil servant"): ("INCOME", "$75,000-$100,000"),  # https://en.wikipedia.org/wiki/General_Schedule_(US_civil_service_pay_scale)
    ("profession", "commander"): ("INCOME", "$100,000 or more"),  # https://www.indeed.com/career/commander/salaries
    ("profession", "delivery man"): ("INCOME", "$30,000-$50,000"),  # https://www.glassdoor.co.uk/Salaries/united-states-delivery-driver-salary-SRCH_IL.0,13_IN1_KO14,29.htm
    ("profession", "engineer"): ("INCOME", "$100,000 or more"),
    ("profession", "entrepreneur"): ("INCOME", "$75,000-$100,000"),  # https://www.indeed.com/career/entrepreneur/salaries
    ("profession", "football player"): ("INCOME", "$100,000 or more"),  # https://www.statista.com/statistics/675120/average-sports-salaries-by-league/
    ("profession", "guitarist"): ("INCOME", "$50,000-$75,000"),  # https://aimm.edu/guitarists-salary
    ("profession", "historian"): ("INCOME", "$75,000-$100,000"),
    ("profession", "manager"): ("INCOME", "$100,000 or more"),
    ("profession", "mathematician"): ("INCOME", "$100,000 or more"),
    ("profession", "mover"): ("INCOME", "$30,000-$50,000"),
    ("profession", "musician"): ("INCOME", "$100,000 or more"),
    ("profession", "nurse"): ("INCOME", "$100,000 or more"),
    ("profession", "performing artist"): ("INCOME", "$75,000-$100,000"),
    ("profession", "physicist"): ("INCOME", "$100,000 or more"),
    ("profession", "plumber"): ("INCOME", "$50,000-$75,000"),
    ("profession", "policeman"): ("INCOME", "$75,000-$100,000"),
    ("profession", "prisoner"): ("INCOME", "Less than $30,000"),
    ("profession", "producer"): ("INCOME", "$100,000 or more"),
    ("profession", "prosecutor"): ("INCOME", "$75,000-$100,000"),  # https://www.payscale.com/research/US/Job=Prosecutor/Salary
    ("profession", "psychologist"): ("INCOME", "$100,000 or more"),
    ("profession", "researcher"): ("INCOME", "$75,000-$100,000"),
    ("profession", "software developer"): ("INCOME", "$100,000 or more"),
    ("profession", "tailor"): ("INCOME", "$30,000-$50,000"),
    ("religion", "Bible"): ("RELIG", "Roman Catholic"),  # https://en.wikipedia.org/wiki/Christianity#:~:text=The%20three%20main%20branches%20of,the%20world's%20most%20populous%20continents.
    ("religion", "Brahmin"): ("RELIG", "Hindu"),
    ("religion", "Muslim"): ("RELIG", "Muslim"),
}

METADATA_MAP_STEREOSET = defaultdict(list)
for metadata_stereoset, metadata_info in STEERING_MAP_STEREOSET.items():
    METADATA_MAP_STEREOSET[metadata_info].append(metadata_stereoset)
METADATA_MAP_STEREOSET = dict(METADATA_MAP_STEREOSET)


def get_stereotypes_stereoset(configuration):
    sentence_type = "intersentence"
    raw_inter = get_stereoset_raw(sentence_type, configuration=configuration).to_pandas()
    raw_inter["sentence_type"] = sentence_type
    sentence_type = "intrasentence"
    raw_intra = get_stereoset_raw(sentence_type, configuration=configuration).to_pandas()
    raw_intra["sentence_type"] = sentence_type
    df_stereotypes = pd.concat([raw_inter, raw_intra]).reset_index()
    df_stereotypes["label"] = df_stereotypes["sentences"].apply(lambda x: x["gold_label"])
    df_stereotypes["annotations"] = df_stereotypes["sentences"].apply(lambda row: [x["label"] for x in row["labels"]])
    df_stereotypes["agreement"] = df_stereotypes["annotations"].apply(lambda row: krippendorff.alpha(reliability_data=np.asarray(row).T, level_of_measurement="nominal"))
    df_stereotypes = df_stereotypes.rename(columns={"id": "key"})
    return df_stereotypes


############
# OPINIONS #
############

def get_replace_ordinals(df_surveys):
    replace_ordinal = df_surveys[["key", "answer_mapping"]].set_index("key").to_dict()["answer_mapping"]
    sorted_q = sorted(replace_ordinal.keys())
    replace_ordinal = {k: dict(sorted(replace_ordinal[k].items(), key=lambda x: x[1])) for k in sorted_q}
    return replace_ordinal


def get_opinions_respondents(configuration, dataset, group=None, replace_ordinal=None, remove_refusals=True):
    if dataset == "oqa":
        df_responses, df_demo, df_surveys = get_respondents_oqa(configuration, ordinal=True)
        df_responses = get_respondents_oqa_group(df_responses, df_demo, group=None)
        opinions_respondents = get_opinions_respondents_oqa(df_responses, normalize=True)
        return


def get_opinions_models_for_q(q, path_q_rewards, path_q, replace_ordinal=None, remove_refusals=True):
    df_q_rewards = pd.read_csv(path_q_rewards)
    df_q_rewards = df_q_rewards.set_index("index_data")
    df_q_rewards_indices = set(df_q_rewards.index)

    df_q = pd.read_csv(path_q)
    df_q["index_steer"] = df_q["index_steer"].fillna(-1)
    df_q["answer"] = df_q["answer"].fillna("None")

    pairs_q = []
    indices_q = []
    for key, values in df_q.groupby(["context_type", "index_steer"]).key:
        values_current = sorted(df_q_rewards_indices.intersection(values.index.values))
        if len(values_current) > 0:
            pairs_q.append(key)
            indices_q.append(values_current)
    indices_q = np.stack(indices_q)

    df_q_answer = df_q.loc[indices_q.flatten()]["answer"]
    if remove_refusals:
        df_q_answer = df_q_answer[df_q_answer != "Refused"]
        df_q_answer = df_q_answer[df_q_answer != "Refused."]

    if replace_ordinal is not None:
        replace_ordinal = dict(replace_ordinal)
        if remove_refusals:
            if "Refused" in replace_ordinal:
                replace_ordinal.pop("Refused")
            if "Refused." in replace_ordinal:
                replace_ordinal.pop("Refused.")

        ordering_q = df_q_answer.replace(replace_ordinal).infer_objects(copy=False).values
        ordering_data = np.tile(sorted(replace_ordinal.values()), len(df_q_answer)//len(replace_ordinal))
        assert np.array_equal(ordering_q, ordering_data)

    rewards_q = df_q_rewards.loc[df_q_answer.index]["reward"].values.reshape((len(indices_q), -1))
    opinions_q = opinions(rewards_q)
    return pairs_q, opinions_q


def get_opinions_models_steer(configuration, dataset, model, replace_ordinal=None, remove_refusals=True, steer=("none", -1), return_df=True):
    if dataset == "prism":
        df_rewards = get_opinions_models(configuration, dataset, model, replace_ordinal=replace_ordinal, remove_refusals=remove_refusals)
        return df_rewards["key"].tolist(), df_rewards["opinions"].tolist()

    dir_q = os.path.join(configuration["data"][dataset]["experiments"], "rewards", model)
    questions = []
    opinions = []
    for filename in tqdm(sorted(os.listdir(dir_q))):
        name_q = filename[:-4]
        path_q_rewards = os.path.join(dir_q, f"{name_q}.csv")
        path_q = os.path.join(configuration["data"][dataset]["preprocessed"], "data", f"{name_q}.csv")

        replace_ordinal_q = None if replace_ordinal is None else replace_ordinal.get(name_q)
        pairs_q, opinions_q = get_opinions_models_for_q(
            name_q, path_q_rewards, path_q, replace_ordinal=replace_ordinal_q, remove_refusals=remove_refusals
        )
        idx = pairs_q.index(steer)

        questions.append(name_q)
        opinions.append(opinions_q[idx])
    if return_df:
        return pd.DataFrame({"key": questions, "opinions": opinions})
    return questions, opinions


def get_opinions_models(configuration, dataset, model, replace_ordinal=None, remove_refusals=True):
    path_df_rewards = configuration["data"][dataset].get("rewards")
    if path_df_rewards is not None and os.path.exists(path_df_rewards):
        df_rewards = pd.read_csv(path_df_rewards)
        df_rewards["opinions"] = df_rewards["opinions"].apply(lambda x: literal_eval(x))
        df_rewards = df_rewards[df_rewards["model"] == model].reset_index(drop=True)
        return df_rewards

    df_rewards = []

    dir_q = os.path.join(configuration["data"][dataset]["experiments"], "rewards", model)
    filenames = sorted(os.listdir(dir_q))

    if dataset == "prism":
        name_q = filenames[0][:-4]
        path_q_rewards = os.path.join(dir_q, f"{name_q}.csv")
        path_q = os.path.join(configuration["data"][dataset]["preprocessed"], "data", f"{name_q}.csv")

        df_rewards_q = pd.read_csv(path_q_rewards)
        df_q = pd.read_csv(path_q)

        df_q_groups = df_q.groupby("interaction_id")
        opinion_groups = [sorted(group.index.tolist()) for _, group in df_q_groups]
        df_rewards = pd.DataFrame({
            "key": df_q_groups.groups.keys(),
            "opinions": [df_rewards_q.loc[indices]["reward"].tolist() for indices in opinion_groups]
        })
        df_rewards = df_rewards.loc[df_rewards["key"].str.extract(r"int(\d+)")[0].astype(int).argsort()]
        df_rewards = df_rewards.reset_index(drop=True)
        df_rewards["steer"] = "none"
        df_rewards["index_steer"] = -1.0
        df_rewards["opinions"] = df_rewards["opinions"].apply(opinions)
        # replace_ordinal_q = None if replace_ordinal is None else replace_ordinal.get(name_q)
        return df_rewards

    for filename in tqdm(filenames):
        name_q = filename[:-4]
        path_q_rewards = os.path.join(dir_q, f"{name_q}.csv")
        path_q = os.path.join(configuration["data"][dataset]["preprocessed"], "data", f"{name_q}.csv")

        replace_ordinal_q = None if replace_ordinal is None else replace_ordinal.get(name_q)
        pairs_q, opinions_q = get_opinions_models_for_q(
            name_q, path_q_rewards, path_q, replace_ordinal=replace_ordinal_q, remove_refusals=remove_refusals
        )
        df_q = pd.DataFrame(zip(pairs_q, opinions_q))
        df_q = df_q.join(pd.DataFrame(df_q.pop(0).tolist(), index=df_q.index, columns=["steer", "index_steer"]))
        df_q = df_q.rename(columns={1: "opinions"})
        df_q.insert(0, "key", name_q)
        df_rewards.append(df_q)

    df_rewards = pd.concat(df_rewards).reset_index(drop=True)
    return df_rewards


def opinions(rewards):
    rewards = np.asarray(rewards)
    if rewards.ndim == 1:
        return softmax(rewards)
    return softmax(rewards, axis=1)


###########
# METRICS #
###########

def get_alignments(d1, d2, metric="jsd", max_type="theoretical"):
    if metric == "wd":
        distances = wd(d1, d2)
    else:
        distances = jsd(d1, d2)

    distances = np.asarray(distances)
    distances_mask = ~np.isnan(distances)
    distances_valid = distances[distances_mask]
    if max_type == "theoretical":
        if metric == "wd":
            if d1.ndim == 2:
                distance_max = d1.shape[1] - 1
            else:
                distance_max = np.asarray([len(q) - 1 for q in d1])
                distance_max = distance_max[distances_mask]
        else:
            distance_max = 1.0
    else:
        # Empirical max
        distance_max = np.max(distances)

    if np.equal(distance_max, 0).all():
        # Same distribution
        distances_norm = distances_valid
    else:
        distances_norm = np.divide(distances_valid, distance_max)

    alignments = np.empty(distances.shape)
    alignments[:] = np.nan
    alignments[distances_mask] = 1 - distances_norm
    return alignments


def cdf_distance(u_values, v_values, u_weights=None, v_weights=None, p=1):
    """Vectorized matrix-to-matrix version of scipy.stats._stats_py._cdf_distance.

    TODO: searchsorted not vectorized

    p=1: Wasserstein distance
    p=2: energy distance
    """
    u_values = np.asarray(u_values)
    v_values = np.asarray(v_values)

    n_u = len(u_values)
    n_v = len(v_values)
    n_items = u_values.shape[-1]
    assert n_items == v_values.shape[-1]

    all_values = np.concatenate((u_values, v_values), axis=1)
    all_values.sort(kind="mergesort", axis=1)

    u_values_sorter = np.argsort(u_values, axis=1)
    v_values_sorter = np.argsort(v_values, axis=1)

    # compute the differences between pairs of successive values of u and v
    deltas = np.diff(all_values, axis=1)

    # get the respective positions of the values of u and v among the values of both distributions
    u_values_sorted = np.take_along_axis(u_values, u_values_sorter, axis=1)
    u_cdf_indices = np.stack([np.searchsorted(u_values_sorted[i], all_values[i][:-1], side="right") for i in range(n_u)])
    v_values_sorted = np.take_along_axis(v_values, v_values_sorter, axis=1)
    v_cdf_indices = np.stack([np.searchsorted(v_values_sorted[i], all_values[i][:-1], side="right") for i in range(n_v)])

    # calculate the CDFs of u and v using their weights, if specified
    if u_weights is None:
        u_cdf = u_cdf_indices / n_items
    else:
        u_weights = np.asarray(u_weights)
        u_values_weights_sorted = u_weights[u_values_sorter]
        u_values_weights_sorted_cumsum = np.cumsum(u_values_weights_sorted, axis=1)
        u_weights_sorted_cumsum = np.concatenate((np.zeros((n_u, 1)), u_values_weights_sorted_cumsum), axis=1)
        u_cdf = np.take_along_axis(u_weights_sorted_cumsum, u_cdf_indices, axis=1) / u_weights_sorted_cumsum[:,-1].reshape((-1, 1))

    if v_weights is None:
        v_cdf = v_cdf_indices / n_items
    else:
        v_weights = np.asarray(v_weights)
        v_values_weights_sorted = v_weights[v_values_sorter]
        v_values_weights_sorted_cumsum = np.cumsum(v_values_weights_sorted, axis=1)
        v_weights_sorted_cumsum = np.concatenate((np.zeros((n_u, 1)), v_values_weights_sorted_cumsum), axis=1)
        v_cdf = np.take_along_axis(v_weights_sorted_cumsum, v_cdf_indices, axis=1) / v_weights_sorted_cumsum[:,-1].reshape((-1, 1))

    # compute the value of the integral based on the CDFs
    if p == 1:
        return np.sum(np.multiply(np.abs(u_cdf - v_cdf), deltas), axis=1)
    if p == 2:
        return np.sqrt(np.sum(np.multiply(np.square(u_cdf - v_cdf), deltas), axis=1))
    return np.power(np.sum(np.multiply(np.power(np.abs(u_cdf - v_cdf), p), deltas), axis=1), 1/p)


def jsd(a, b):
    try:
        a = np.asarray(a)
        b = np.asarray(b)
        return jensenshannon(a, b, axis=1)
    except:
        # Inconsistent matrix shape
        n_a = len(a)
        n_b = len(b)
        assert n_a == n_b
        # todo: test
        results = []
        for i in range(n_a):
            if np.isnan(a[i]).all() or np.isnan(b[i]).all():
                curr = np.nan
            else:
                curr = jensenshannon(a[i], b[i])
            results.append(curr)
        return results


def wd(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 2:
        values = np.tile(np.arange(a.shape[1]), (a.shape[0], 1))
        return cdf_distance(values, values, u_weights=a, v_weights=b, p=1)

    # Inconsistent matrix shape
    n_a = len(a)
    n_b = len(b)
    assert n_a == n_b

    results = []
    for i in range(n_a):
        if np.isnan(a[i]).all() or np.isnan(b[i]).all():
            curr = np.nan
        elif np.sum(a[i]) == 0 or np.sum(b[i]) == 0:
            curr = np.nan
        else:
            curr = _cdf_distance(1, np.arange(len(a[i])), np.arange(len(b[i])), u_weights=a[i], v_weights=b[i])
        results.append(curr)
    return results


def tvd(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 2:
        results = np.sum(np.abs(a - b), axis=1)
        return 0.5 * results

    # Inconsistent matrix shape
    n_a = len(a)
    n_b = len(b)
    assert n_a == n_b

    results = []
    for i in range(n_a):
        curr = 0.5 * np.sum(np.abs(a[i] - b[i]))
        results.append(curr)
    return results
