"""Charlson comorbidity index (Quan et al., Med Care 2005;43:1130-9) from ICD-9-CM and ICD-10 codes,
and explicit sepsis codes (Angus explicit plus ICD-10 equivalents) for the sensitivity definition."""
import re


def _rng(a, b):
    """Expand a code range such as 'I425-I429' or 'C00-C26' into prefixes."""
    m1, m2 = re.match(r"([A-Z]?)(\d+)$", a), re.match(r"([A-Z]?)(\d+)$", b)
    lead, x, y = m1.group(1), m1.group(2), m2.group(2)
    return [f"{lead}{i:0{len(x)}d}" for i in range(int(x), int(y) + 1)]


def _expand(spec):
    out = []
    for s in spec.split():
        out += _rng(*s.split("-")) if "-" in s else [s]
    return tuple(out)


ICD10 = {
    "mi": "I21 I22 I252", "chf": "I099 I110 I130 I132 I255 I420 I425-I429 I43 I50 P290",
    "pvd": "I70 I71 I731 I738 I739 I771 I790 I792 K551 K558 K559 Z958 Z959", "cvd": "G45 G46 H340 I60-I69",
    "dementia": "F00-F03 F051 G30 G311", "copd": "I278 I279 J40-J47 J60-J67 J684 J701 J703",
    "rheum": "M05 M06 M315 M32-M34 M351 M353 M360", "pud": "K25-K28",
    "liver_mild": "B18 K700-K703 K709 K713-K715 K717 K73 K74 K760 K762-K764 K768 K769 Z944",
    "dm": "E100 E101 E106 E108 E109 E110 E111 E116 E118 E119 E120 E121 E126 E128 E129 E130 E131 E136 E138 E139 E140 E141 E146 E148 E149",
    "dm_cc": "E102-E105 E107 E112-E115 E117 E122-E125 E127 E132-E135 E137 E142-E145 E147",
    "hemi": "G041 G114 G801 G802 G81 G82 G830-G834 G839",
    "renal": "I120 I131 N032-N037 N052-N057 N18 N19 N250 Z490-Z492 Z940 Z992",
    "cancer": "C00-C26 C30-C34 C37-C41 C43 C45-C58 C60-C76 C81-C85 C88 C90-C97",
    "liver_severe": "I850 I859 I864 I982 K704 K711 K721 K729 K765-K767", "mets": "C77-C80", "aids": "B20-B22 B24",
}
ICD9 = {
    "mi": "410 412", "chf": "39891 40201 40211 40291 40401 40403 40411 40413 40491 40493 4254-4259 428",
    "pvd": "0930 4373 440 441 4431-4439 4471 5571 5579 V434", "cvd": "36234 430-438", "dementia": "290 2941 3312",
    "copd": "4168 4169 490-505 5064 5081 5088", "rheum": "4465 7100-7104 7140-7142 7148 725", "pud": "531-534",
    "liver_mild": "07022 07023 07032 07033 07044 07054 0706 0709 570 571 5733 5734 5738 5739 V427",
    "dm": "2500-2503 2508 2509", "dm_cc": "2504-2507", "hemi": "3341 342 343 3440-3446 3449",
    "renal": "40301 40311 40391 40402 40403 40412 40413 40492 40493 582 5830-5837 585 586 5880 V420 V451 V56",
    "cancer": "140-172 1740-1958 200-208 2386", "liver_severe": "4560-4562 5722-5728", "mets": "196-199", "aids": "042-044",
}
P10 = {k: _expand(v) for k, v in ICD10.items()}
P9 = {k: _expand(v) for k, v in ICD9.items()}
W = {"mi": 1, "chf": 1, "pvd": 1, "cvd": 1, "dementia": 1, "copd": 1, "rheum": 1, "pud": 1, "liver_mild": 1, "dm": 1,
     "dm_cc": 2, "hemi": 2, "renal": 2, "cancer": 2, "liver_severe": 3, "mets": 6, "aids": 6}


def charlson_index(codes, versions):
    has = set()
    for c, v in zip(codes, versions):
        c = str(c).replace(".", "").upper()
        table = P10 if int(v) == 10 else P9
        for k, pref in table.items():
            if c.startswith(pref):
                has.add(k)
    if "liver_severe" in has: has.discard("liver_mild")
    if "dm_cc" in has: has.discard("dm")
    if "mets" in has: has.discard("cancer")
    return sum(W[k] for k in has)


SEPSIS10 = ("A40", "A41", "R6520", "R6521", "A021", "A227", "A267", "A327", "B377", "T8144")
SEPSIS9 = ("99591", "99592", "78552", "038")


def sepsis_icd(codes, versions):
    for c, v in zip(codes, versions):
        c = str(c).replace(".", "").upper()
        if (int(v) == 10 and c.startswith(SEPSIS10)) or (int(v) == 9 and c.startswith(SEPSIS9)):
            return True
    return False
