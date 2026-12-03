"""Pure English renderer from the user-delivered persona bank.

The delivered literal codebooks and pure description functions are retained so
known facts use the same wording. I/O, sampling and command-line code from the
attachment are omitted. Unknown/not-applicable values are omitted from text.
"""
from __future__ import annotations
import csv
from pathlib import Path


def load_titles(path: str | Path | None = None) -> dict:
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return {row["code"]: row["title"] for row in csv.DictReader(handle)}

BRACKETS = {'income_total': {'b1': 'under 20,000 yuan', 'b2': '20,000 to under 50,000 yuan', 'b3': '50,000 to under 100,000 yuan', 'b4': '100,000 to under 200,000 yuan', 'b5': '200,000 yuan or more'}, 'food': {'b1': 'under 6,000 yuan', 'b2': '6,000 to under 15,000 yuan', 'b3': '15,000 to under 30,000 yuan', 'b4': '30,000 to under 60,000 yuan', 'b5': '60,000 yuan or more'}, 'clothing': {'b1': 'under 1,000 yuan', 'b2': '1,000 to under 3,000 yuan', 'b3': '3,000 to under 8,000 yuan', 'b4': '8,000 to under 20,000 yuan', 'b5': '20,000 yuan or more'}, 'housing_transport_other': {'b1': 'under 2,000 yuan', 'b2': '2,000 to under 6,000 yuan', 'b3': '6,000 to under 15,000 yuan', 'b4': '15,000 to under 40,000 yuan', 'b5': '40,000 yuan or more'}, 'education_spend': {'b1': 'under 1,000 yuan', 'b2': '1,000 to under 5,000 yuan', 'b3': '5,000 to under 15,000 yuan', 'b4': '15,000 to under 40,000 yuan', 'b5': '40,000 yuan or more'}, 'health_spend': {'b1': 'under 1,000 yuan', 'b2': '1,000 to under 3,000 yuan', 'b3': '3,000 to under 10,000 yuan', 'b4': '10,000 to under 30,000 yuan', 'b5': '30,000 yuan or more'}, 'assets': {'b1': 'under 10,000 yuan', 'b2': '10,000 to under 50,000 yuan', 'b3': '50,000 to under 200,000 yuan', 'b4': '200,000 to under 500,000 yuan', 'b5': '500,000 yuan or more'}, 'debt': {'none': 'no debt', 'd1': 'above 0 to 10,000 yuan', 'd2': 'above 10,000 to 20,000 yuan', 'd3': 'above 20,000 to 50,000 yuan', 'd4': 'above 50,000 to 100,000 yuan', 'd5': 'above 100,000 to 200,000 yuan', 'd6': 'above 200,000 to 300,000 yuan', 'd7': 'above 300,000 to 500,000 yuan', 'd8': 'above 500,000 to 1,000,000 yuan', 'd9': 'above 1,000,000 to 2,000,000 yuan', 'd10': 'above 2,000,000 to 5,000,000 yuan', 'd11': 'above 5,000,000 yuan'}}

AGE = {'18_24': '18–24', '25_34': '25–34', '35_44': '35–44', '45_54': '45–54', '55_64': '55–64', '65_plus': '65 or older'}

GENDER = {'male': 'man', 'female': 'woman'}

REGION = {'east': 'eastern China', 'central': 'central China', 'west': 'western China', 'northeast': 'northeastern China'}

URBAN = {'urban': 'an urban area', 'rural': 'a rural area'}

EDUCATION = {'primary_or_below': 'primary school or below', 'junior': 'junior high', 'senior_vocational': 'senior high or vocational school', 'college': "a college or bachelor's degree", 'graduate': 'a graduate degree'}

EDUCATION_DETAIL = {'1': 'no schooling', '2': 'primary school', '3': 'junior high', '4': 'academic senior high', '5': 'vocational senior high', '6': 'technical school', '7': 'secondary specialized school', '8': 'junior college', '9': "a bachelor's degree", '10': "a master's degree", '11': 'a doctorate'}

DETAIL_BAND = {'1': 'primary_or_below', '2': 'primary_or_below', '3': 'junior', '4': 'senior_vocational', '5': 'senior_vocational', '6': 'senior_vocational', '7': 'senior_vocational', '8': 'college', '9': 'college', '10': 'graduate', '11': 'graduate'}

MARITAL = {'married': 'married', 'cohabiting': 'cohabiting', 'previously_married': 'previously married', 'never_married': 'never married'}

EMPLOYMENT = {'employed': 'employed', 'self_employed': 'self-employed', 'farming': 'farming', 'not_working': 'not working', 'retired': 'retired'}

OCCUPATION = {'manager': 'a manager', 'professional': 'a professional', 'clerical': 'a clerical worker', 'service': 'a service worker', 'agriculture': 'an agricultural worker', 'production_transport': 'a production or transport worker'}

CODE_CLASS = {'1': 'manager', '2': 'professional', '3': 'clerical', '4': 'service', '5': 'agriculture', '6': 'production_transport'}

HOUSING = {'owned': 'owned housing', 'rented': 'rented housing', 'other': 'other housing'}

INCOME_SOURCE = {'wage': 'wages', 'business': 'a business', 'agriculture': 'agriculture', 'property': 'property', 'transfer': 'transfers', 'mixed': 'no single source'}

DEBT_TYPE = {'housing': 'a housing loan', 'consumer_credit': 'consumer credit', 'education': 'education debt', 'medical': 'medical debt'}

RISK = {'high': 'high', 'slightly_high': 'slightly high', 'average': 'average', 'slightly_low': 'slightly low', 'none': 'no stated'}

LITERACY = {'both_correct': 'answered both the interest and inflation questions correctly', 'interest_only': 'answered only the interest question correctly', 'inflation_only': 'answered only the inflation question correctly', 'neither_correct': 'answered neither financial question correctly'}

SURPLUS = {'surplus': 'income exceeds spending', 'balance': 'income and spending are roughly balanced', 'deficit': 'spending exceeds income'}

INSURANCE = {'social_medical': 'social medical insurance', 'social_pension': 'social pension insurance', 'commercial_medical': 'commercial medical insurance', 'commercial_life': 'commercial life insurance', 'commercial_pension': 'commercial pension insurance'}

INVESTMENT = {'stock': 'stocks', 'fund': 'funds', 'bond': 'bonds', 'futures': 'futures', 'warrant': 'warrants', 'housing_speculation': 'housing speculation', 'fx': 'foreign exchange', 'other': 'other investments'}

TRUST = {'trust': 'most people can be trusted', 'depends': 'whether people can be trusted depends', 'distrust': 'most people cannot be trusted'}

MAJOR = {'1': 'philosophy', '2': 'economics', '3': 'law', '4': 'education', '5': 'literature', '6': 'history', '7': 'science', '8': 'engineering', '9': 'agriculture', '10': 'medicine', '11': 'military science', '12': 'management', '13': 'arts', '99': 'another field'}

COLLEGE_BACHELOR = {'1': 'a Project 985 university', '2': 'a Project 211 university', '3': 'another first-tier university', '4': 'a second-tier university', '5': 'a third-tier university', '6': 'another full-time college', '7': 'a part-time program', '8': 'another college'}

COLLEGE_JUNIOR = {'1': 'the first junior-college admission batch', '2': 'the second junior-college admission batch', '3': 'a part-time junior-college program', '4': 'another junior-college program'}

SPEND = [('consumption.food', 'food', 'food'), ('consumption.clothing', 'clothing', 'clothing'), ('consumption.housing', 'housing_transport_other', 'housing'), ('consumption.transport_comm', 'housing_transport_other', 'transport and communication'), ('consumption.education', 'education_spend', 'education'), ('consumption.health', 'health_spend', 'health'), ('consumption.other', 'housing_transport_other', 'other items')]

CORE = ['decision_maker.age_group', 'decision_maker.gender', 'decision_maker.education', 'decision_maker.employment_status', 'decision_maker.marital_status', 'decision_maker.occupation', 'household.region', 'household.urban_rural', 'household.household_size', 'household.has_child_under_18', 'household.has_elder_65plus', 'household.housing_tenure', 'income.household_income_bracket', 'income.main_income_source', 'consumption.total', 'consumption.food', 'consumption.clothing', 'consumption.housing', 'consumption.transport_comm', 'consumption.education', 'consumption.health', 'consumption.other']

def known(value):
    return isinstance(value, str) and value not in ('', 'unknown')

def _join(items):
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    return ', '.join(items[:-1]) + ' and ' + items[-1]

def _period(raw):
    year = raw.get('provenance.reference_year', '')
    if year.isdigit() and len(year) == 4:
        return f'in {year}'
    return 'over the past 12 months'

def _title(raw, titles):
    code = raw.get('decision_maker.occupation_code', 'unknown')
    if not known(code):
        return ''
    return titles.get(code, '')

def _coarse_matches(raw):
    code = raw.get('decision_maker.occupation_code', 'unknown')
    occupation = raw.get('decision_maker.occupation', 'unknown')
    if not known(code) or not known(occupation) or occupation == 'self_employed':
        return False
    return CODE_CLASS.get(code[0]) == occupation

def render_persona(raw, titles=None):
    """English profile. Unknown answers are omitted. Occupation titles stay official names."""
    if titles is None:
        titles = load_titles()
    text, _expected = _compose(raw, titles)
    return text

def _compose(raw, titles):
    expected = []
    title = _title(raw, titles)
    employment = raw.get('decision_maker.employment_status', 'unknown')
    occupation = raw.get('decision_maker.occupation', 'unknown')
    age = raw.get('decision_maker.age_group', 'unknown')
    gender = raw.get('decision_maker.gender', 'unknown')
    detail = raw.get('decision_maker.education_detail', 'unknown')
    if known(gender) and known(age) and (age == '65_plus'):
        who = f'A {GENDER[gender]} aged 65 or older'
        expected += [GENDER[gender], 'aged 65 or older']
    elif known(gender) and known(age):
        who = f'A {AGE[age]}-year-old {GENDER[gender]}'
        expected += [AGE[age], GENDER[gender]]
    elif known(age) and age == '65_plus':
        who = 'A person aged 65 or older'
        expected.append('aged 65 or older')
    elif known(age):
        who = f'A {AGE[age]}-year-old person'
        expected.append(AGE[age])
    elif known(gender):
        who = f'A {GENDER[gender]}'
        expected.append(GENDER[gender])
    else:
        who = 'A person'
    place = []
    if known(raw.get('household.urban_rural', 'unknown')):
        place.append(URBAN[raw['household.urban_rural']])
        expected.append(URBAN[raw['household.urban_rural']])
    if known(raw.get('household.region', 'unknown')):
        place.append(REGION[raw['household.region']])
        expected.append(REGION[raw['household.region']])
    if len(place) == 2:
        located = f' in {place[0]} of {place[1]}'
    elif place:
        located = f' in {place[0]}'
    else:
        located = ''
    marital = ''
    if known(raw.get('decision_maker.marital_status', 'unknown')):
        marital = f", {MARITAL[raw['decision_maker.marital_status']]}"
        expected.append(MARITAL[raw['decision_maker.marital_status']])
    schooling = ''
    if detail == '1':
        schooling = ', who has no schooling'
        expected.append('no schooling')
    elif known(detail):
        schooling = f', whose schooling is {EDUCATION_DETAIL[detail]}'
        expected.append(EDUCATION_DETAIL[detail])
    elif known(raw.get('decision_maker.education', 'unknown')):
        schooling = f", whose schooling is {EDUCATION[raw['decision_maker.education']]}"
        expected.append(EDUCATION[raw['decision_maker.education']])
    work = _work_clause(employment, occupation, title, raw, expected)
    opening = f'{who}{located}{marital}{schooling}{work}.'
    school_bits = []
    major = raw.get('decision_maker.major_code', 'unknown')
    if known(major):
        school_bits.append(f'The field of study is {MAJOR[major]}')
        expected.append(MAJOR[major])
    tier = raw.get('decision_maker.college_tier', 'unknown')
    if known(tier) and tier != '0' and known(detail):
        tier_map = COLLEGE_JUNIOR if detail == '8' else COLLEGE_BACHELOR if detail in {'9', '10', '11'} else None
        if tier_map and tier in tier_map:
            school_bits.append(f'The college is {tier_map[tier]}')
            expected.append(tier_map[tier])
    household = _household_clause(raw, expected)
    money = _money_clause(raw, expected)
    extra = _extra_clause(raw, expected)
    sentences = [opening]
    if school_bits:
        sentences.append('. '.join(school_bits) + '.')
    if household:
        sentences.append(household)
    if money:
        sentences.append(money)
    if extra:
        sentences.append(extra)
    return (' '.join(sentences), expected)

def _work_clause(employment, occupation, title, raw, expected):
    past = known(employment) and employment in {'not_working', 'retired'}
    role = ''
    if known(employment):
        role = f'is {EMPLOYMENT[employment]}'
        expected.append(role)
    use_coarse = known(occupation) and occupation != 'self_employed' and (not past) and (_coarse_matches(raw) or not known(raw.get('decision_maker.occupation_code', 'unknown')))
    if use_coarse:
        if role:
            role = f'{role} as {OCCUPATION[occupation]}'
        else:
            role = f'works as {OCCUPATION[occupation]}'
        expected.append(OCCUPATION[occupation])
    if title and past:
        expected.append(title)
        record = f'The occupation title on record is {title}'
        if role:
            return f', who {role}. {record}'
        return f'. {record}'
    if title:
        expected.append(title)
        titled = f'with the occupation title {title}'
        if role:
            return f', who {role}, {titled}'
        return f', {titled}'
    if not role:
        return ''
    return f', who {role}'

def _household_clause(raw, expected):
    bits = []
    size = raw.get('household.household_size', 'unknown')
    housing = raw.get('household.housing_tenure', 'unknown')
    if known(size):
        size_text = '5 or more people' if size == '5_plus' else f"{size} {('person' if size == '1' else 'people')}"
        if known(housing):
            bits.append(f'The household has {size_text} in {HOUSING[housing]}')
            expected.append(HOUSING[housing])
        else:
            bits.append(f'The household has {size_text}')
        expected.append(size_text)
    elif known(housing):
        bits.append(f'The household lives in {HOUSING[housing]}')
        expected.append(HOUSING[housing])
    child = raw.get('household.has_child_under_18', 'unknown')
    if child == 'yes':
        bits.append('It includes a child under 18')
        expected.append('includes a child under 18')
    elif child == 'no':
        bits.append('It does not include a child under 18')
        expected.append('does not include a child under 18')
    elder = _elder_sentence(raw, expected)
    if elder:
        bits.append(elder)
    if not bits:
        return ''
    text = '. '.join(bits)
    if not text.endswith('.'):
        text += '.'
    return text

def _elder_sentence(raw, expected):
    flag = raw.get('household.has_elder_65plus', 'unknown')
    if not known(flag):
        return ''
    alone = raw.get('household.household_size') == '1'
    person_is_elder = raw.get('decision_maker.age_group') == '65_plus'
    if flag == 'yes' and person_is_elder and alone:
        expected.append('only household member')
        return 'The person is the only household member and is aged 65 or older'
    if flag == 'yes' and person_is_elder:
        expected.append('including this person')
        return 'Someone in the household is aged 65 or older, including this person'
    if flag == 'yes':
        expected.append('coresident adult aged 65 or older')
        return 'A coresident adult aged 65 or older lives in the household'
    expected.append('No one in the household is aged 65 or older')
    return 'No one in the household is aged 65 or older'

def _money_clause(raw, expected):
    period = _period(raw)
    bits = []
    income = raw.get('income.household_income_bracket', 'unknown')
    if known(income):
        phrase = BRACKETS['income_total'][income]
        bits.append(f'Household income {period} was {phrase}')
        expected.append(phrase)
    source = raw.get('income.main_income_source', 'unknown')
    if known(source):
        bits.append(f'The main income source was {INCOME_SOURCE[source]}')
        expected.append(INCOME_SOURCE[source])
    personal = raw.get('income.personal_income_bracket', 'unknown')
    if known(personal):
        phrase = BRACKETS['income_total'][personal]
        bits.append(f'Personal work income {period} was {phrase}')
        expected.append(phrase)
    total = raw.get('consumption.total', 'unknown')
    if known(total):
        phrase = BRACKETS['income_total'][total]
        bits.append(f'Total household spending was {phrase}')
        expected.append(phrase)
    spent = []
    for column, scale, label in SPEND:
        code = raw.get(column, 'unknown')
        if known(code):
            phrase = BRACKETS[scale][code]
            spent.append(f'{phrase} on {label}')
            expected.append(phrase)
    sentences = []
    if bits:
        sentences.append('. '.join(bits) + '.')
    if spent:
        sentences.append('Spending was ' + _join(spent) + '.')
    return ' '.join(sentences)

def _extra_clause(raw, expected):
    bits = []
    assets = raw.get('extended.financial_asset_bracket', 'unknown')
    if known(assets):
        phrase = BRACKETS['assets'][assets]
        bits.append(f'Financial assets were {phrase}')
        expected.append(phrase)
    debt_amount = raw.get('extended.debt_amount_bracket', 'unknown')
    debt_type = raw.get('extended.debt_type', 'unknown')
    if debt_amount == 'none':
        bits.append('The household has no debt')
        expected.append('no debt')
    elif known(debt_amount):
        amount = BRACKETS['debt'][debt_amount]
        if known(debt_type):
            kinds = _join([DEBT_TYPE[token] for token in debt_type.split('|') if token in DEBT_TYPE])
            bits.append(f'Debt is {kinds}, amounting to {amount}')
            expected.append(kinds)
        else:
            bits.append(f'Debt amounts to {amount}')
        expected.append(amount)
    status = raw.get('extended.income_expenditure_status', 'unknown')
    if known(status):
        bits.append(f'The household reports that {SURPLUS[status]}')
        expected.append(SURPLUS[status])
    risk = raw.get('extended.risk_preference', 'unknown')
    if risk == 'none':
        bits.append('The person has no risk preference')
        expected.append('has no risk preference')
    elif known(risk):
        bits.append(f'The person has {RISK[risk]} risk preference')
        expected.append(f'{RISK[risk]} risk preference')
    literacy = raw.get('extended.financial_literacy', 'unknown')
    if known(literacy):
        bits.append(f'The person {LITERACY[literacy]}')
        expected.append(LITERACY[literacy])
    insurance = raw.get('extended.insurance_coverage', 'unknown')
    if insurance == 'none':
        bits.append('Insurance coverage is none')
        expected.append('Insurance coverage is none')
    elif known(insurance):
        cover = _join([INSURANCE[token] for token in insurance.split('|') if token in INSURANCE])
        if cover:
            bits.append(f'Insurance coverage is {cover}')
            expected.append(cover)
    investment = raw.get('extended.investment_activity', 'unknown')
    if investment == 'none':
        bits.append('The household reports no investment activity')
        expected.append('no investment activity')
    elif known(investment):
        kinds = _join([INVESTMENT[token] for token in investment.split('|') if token in INVESTMENT])
        if kinds:
            bits.append(f'The household reports investments in {kinds}')
            expected.append(kinds)
    trust = raw.get('extended.general_trust', 'unknown')
    if known(trust):
        bits.append(f'The person says {TRUST[trust]}')
        expected.append(TRUST[trust])
    if not bits:
        return ''
    return '. '.join(bits) + '.'

def check_persona(persona, raw, titles=None):
    """Confirm the text states the known fields and does not invent the omitted ones."""
    if titles is None:
        titles = load_titles()
    problems = []
    _text, expected = _compose(raw, titles)
    for phrase in expected:
        if phrase not in persona:
            problems.append(f'missing {phrase!r}')
    if 'unknown' in persona.lower():
        problems.append('unknown leaked into the text')
    if raw.get('household.household_size') == '1' and 'coresident' in persona:
        problems.append('one-person household described as having a coresident')
    if 'not a calculation' in persona or 'not required to add up' in persona:
        problems.append('method note leaked into the persona')
    title = _title(raw, titles)
    if title and persona.count(title) != 1:
        problems.append('occupation title missing or repeated')
    if not title and 'occupation title' in persona:
        problems.append('occupation title invented')
    occupation = raw.get('decision_maker.occupation', 'unknown')
    if not known(occupation) or occupation == 'unknown':
        for phrase in OCCUPATION.values():
            if phrase in persona:
                problems.append('coarse occupation invented')
                break
    return problems
