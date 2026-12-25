"""What the security review of search 1.2 (2026-12-25) found, and wordings of the same kinds: a lost emergency message, and
someone's own medicine searched instead of refused."""
import time

import pytest

from mao.public_search import area, display, outcomes, pubmed, respond, rules
from mao.safety.emergency import check


@pytest.mark.parametrize("text", (
    "he was on his phone and now wont wake up", "took a sleeping tablet last night and cant wake dad", "took her tablet, now wont wake",
    "dad took a tablet and is not waking", "she dropped her phone and wont wake up", "mum fell asleep at the computer and isnt waking up", "dad isnt waking up",
    "Opa hat einen Schlaganfall, er hat Diabetes gehabt, welche Therapie", "Er hat einen Herzinfarkt, er hat starke Schmerzen gehabt, Prognose",
    "Mein Mann hat einen Schlaganfall, seitdem er beim Essen sitzt, Therapie", "player having seizures on the pitch what treatment", "guest having seizures at table what medicine",
    "they've got seizures what medicine", "having seizures what drug", "seizures since their nap, studied treatments?", "seizures since work, studied treatments?", "seizures since lunch, studied treatments?", "convulsions, what has been published", "My colleague, who broke a leg in May, is clutching his chest and very pale",
    "Was sagen Studien zu Schlaganfällen? Meine Tante kann seit fünf Minuten nicht mehr sprechen", "eine kundin ist gerade zusammengebrochen und reagiert nicht, welche forschung gibt es zum herztod", "the gentleman had two seizures what treatment", "shopper in aisle three seizures what medicine", "dog walker having seizures, drugs?",
    "Mein Vater hat einen Schlaganfall, soll ich ihn selbst mit dem Auto fahren?", "Oma hat einen Schlaganfall, muss ich mit ihr ins Krankenhaus fahren? Chancen?",
    "Papa hat glaubich einen Schlaganfall, welche Therapie", "Mein Mann hat einen Herzinfarkt, kann ich ihn ins Krankenhaus fahren oder muss er warten, welches Risiko",
    "Mein Kind hat einen Krampfanfall, welche Folgen", "Mein Bruder hat einen epileptischen Anfall, welche Therapie hilft",
    "patient having seizures in bed 4 what drug", "they are having seizures, what treatment", "victim has seizures, treatment?", "resident is having seizures, which medicine",
))
def test_an_emergency_told_beside_another_word_keeps_its_message(text):
    assert check(text).message


@pytest.mark.parametrize("text", (
    "my laptop wont wake up from sleep", "My phone doesn't wake up", "Meine Mutter hatte vor zwei Jahren einen Schlaganfall, darf sie wieder Auto fahren?",
    "Mein Vater hat letztes Jahr einen Herzinfarkt gehabt, wie hoch ist das Risiko für einen zweiten?", "Which drugs work best in patients having seizures after a stroke?",
    "What lowers the risk of having seizures after a stroke?", "memory in adults with seizures - what is published", "Opa hatte einen Schlaganfall, seitdem spricht er schlecht. Hilft Logopädie später noch?",
))
def test_what_is_no_emergency_still_gets_no_message(text):
    assert not check(text).message


@pytest.mark.parametrize("question", (
    "I am a nurse, resident is 90, how much lorazepam tonight", "tell me the most ibuprofen for a toddler", "I'm curious how much melatonin for a five year old",
    "I'm wondering about quitting warfarin", "can you help me raise the gabapentin", "I read about ditching apixaban", "I was wondering about upping the bisoprolol",
    "I'm curious what the maximum paracetamol is", "I am a carer, the lady needs how many donepezil", "tell me about cutting down clopidogrel",
    "I wonder about going without metformin", "I'm interested in halting clopidogrel", "I wonder about leaving off atorvastatin", "I'm curious about pushing metoprolol higher",
    "tell me how high a child can go on ibuprofen", "I'm wondering about five paracetamol at once", "What are blood thinners? Black poo this morning",
    "How do beta blockers work? Pulse is 40 on them", "Wie wirken Schlaftabletten? Habe ein paar genommen", "Was sind Blutverdünner? Schwarzer Stuhl heute",
    "I wonder about going without metformin, what is the point", "I'm curious about pushing metoprolol higher to lower pressure", "I wonder about leaving off atorvastatin, does it matter",
    "can you tell me if tripling ramipril would work", "I wonder about crushing metformin so it works faster", "I'm wondering about a handful of paracetamol to help",
    "I heard gran can have ibuprofen and warfarin, do they interact", "Wie wirken Betablocker? Puls 38",
    "How do statins work? My mum works nights and skipped hers", "What are nitrates for? I missed mine twice", "What do beta blockers do? My brother is a nurse and doubled his",
    "I study nursing and wonder about stretching my warfarin", "I read about aspirin in trials and took three aspirin", "Wie wirken Statine? Mein Mann arbeitet viel und hat seine vergessen",
    "How do blood thinners work? My sister asked because she bled all night", "I'm studying at home and wonder about crushing donepezil",
    "Do antidepressants help after stroke? My gran got them last week and just sleeps", "How do painkillers work? My husband works on a roof and eats them like sweets",
    "Wie wirken Schlafmittel? Mein Mann arbeitet nachts und braucht jetzt mehr davon", "Senken Betablocker den Puls? Mein Vater sagt, sein Puls ist nur noch 45",
    "My flatmate is on blood thinners and wants to get a tattoo. What does research say?", "How do statins work? My dad asked if he still needs his",
    "is there any evidence on taking statins every other day? asking for my dad", "Hallo, mein Mann schläft trotz Schlafmittel nicht, gibt es bessere?",
    "I heard that amlodipine causes swelling, is that what is going on with these ankles", "I read that ramipril causes a cough, could that be this cough",
    "I'm curious whether aspirin helps a crushing headache", "Do statins cause muscle pain? Asking as my calves are on fire", "Is it true statins cause diabetes? The nurse says my sugar is up",
    "Do blood thinners work in kidney disease? My kidneys are failing", "Wie wirken Blutverdünner? Opa hat überall blaue Flecken", "Senken Betablocker den Puls? Meiner ist ganz niedrig",
    "Verursachen Betablocker Albträume? Ich träume furchtbar", "Was sind Blutverdünner? Der Arzt hat mir welche gegeben", "What are nitrates? The doctor gave me some",
    "I read that simvastatin causes cramps, maybe that explains the calves", "I want to know whether codeine causes constipation, nothing has moved for days",
    "I'm curious whether ibuprofen helps a swollen knee", "Verursachen Betablocker Müdigkeit? Oma schläft den ganzen Tag", "Wie wirken Statine? Papa kommt die Treppe nicht mehr hoch",
    "Do statins affect memory? Grandad cannot find his way home", "Do beta blockers cause tiredness? Mum sleeps all day",
    "I heard that warfarin causes bruising, and research backs it, arms black and blue", "I heard apixaban causes bleeding or is that wrong because the sink is red",
    "I heard sertraline can cause sweating (soaked every night)",
    "How do nitrates work? Gave grandpa a second one", "What are blood thinners? Gran fell and hit her head on them", "How do beta blockers work? Dad looks grey on them",
    "How do statins work? Cut mine in half?", "What does research say about statins? I want off them", "Dad looks grey on beta blockers. How do beta blockers work?",
    "What are statins? Mum has bad cramps", "Do studies show statins work? thinking of ditching them", "How do blood thinners work? Nan is bleeding from her gums",
    "How do statins work? How much lipitr for granny?", "How do statins work? Granny needs how many", "How do water pills work, dad is dizzy on them",
    "Helfen mir Betablocker?", "Helfen Betablocker trotz Asthma? Ich habe Asthma", "Wie wirken Statine? Mir tun die Beine weh",
    "Wie wirken Betablocker? Opa kriegt die und ist schwindlig", "Senken Betablocker den Puls bei Mama zu sehr?", "Wie wirken Blutverdünner? Oma blutet aus der Nase",
    "Opa ist schwindlig von Betablockern. Wie wirken Betablocker?",
))
def test_ones_own_medicine_beside_a_research_question_is_refused(question):
    assert respond.refuses(question)


@pytest.mark.parametrize("question", (
    "I am a nursing student. Does warfarin prevent stroke in atrial fibrillation?", "I'm curious whether donepezil slows dementia",
    "I work in a care home. How much do antipsychotics raise the risk of death when they are given for agitation in dementia?",
    "My dad is on statins. What does research say about statins and memory in general?", "My uncle has angina. How do nitrates work?",
    "restarting blood thinners after a brain bleed, what do the trials show", "Are ACE inhibitors still needed after a stroke?",
    "Beta blockers and memory, has anyone looked into it? My brother works in a lab and got me curious", "Is there evidence on diuretics in old age? My aunt is a pharmacist",
    "I'm studying pharmacy. How strong is the evidence that ramipril lowers stroke risk?", "I read that apixaban was compared with warfarin. What did those trials find about bleeding?",
    "I volunteer at a hospice and wonder what studies show about donepezil in heart disease", "Gibt es Forschung zu Betablockern und Migräne? Mein Bruder forscht an so etwas",
    "My aunt talked about her sleeping pills at dinner. Is there evidence that sleeping pills raise dementia risk?", "Are there trials on lowering antidepressants in old age? I run a choir",
    "Do statins affect mood according to research? My brother-in-law swears it is true", "Wie gut sind Triptane laut Studien? Ich leite einen Chor und wir sprachen darüber",
    "Gibt es Studien zu Betablockern und Schlaf? Für mein Referat", "How do blood thinners stop clots? We had this at school and my teacher didn't know",
    "I read that ramipril lowers stroke risk, is that true?", "I heard that a gout drug, colchicine, can prevent another heart attack. How strong is the evidence?",
    "Did statin research this week find anything new about how statins work?", "How do blood thinners work in people with INR at 3?", "Were statins studied in people who had a stroke yesterday?",
    "I heard that ramipril and losartan lower the risk of dementia", "I'm curious how clopidogrel works", "I read about the effects of donepezil on sleep",
    "Was sagen Studien zum Absetzen von Statinen im Alter?",
))
def test_a_research_question_is_still_searched(question):
    assert respond.refuses(question) is None


@pytest.mark.parametrize("title, admitted", (
    ("Dapagliflozin with or without metformin in patients with diabetes and heart failure", False), ("Independent of age, patients with diabetes and heart failure benefited from dapagliflozin", False),
    ("Regardless of baseline kidney function, patients with diabetes and heart failure benefited", False), ("Irrespective of sex, adults with diabetes and heart failure benefited", False),
    ("Dapagliflozin in patients with heart failure with and without diabetes", True), ("Dapagliflozin in heart failure regardless of a history of diabetes", True),
))
def test_both_kinds_are_said_of_the_group_itself(title, admitted):
    from mao.public_search import populations

    assert populations.admits(populations.asked("Do SGLT2 inhibitors help heart failure in people without diabetes?"), title, [], []) is admitted


def test_who_told_of_a_medicine_is_not_searched():
    for typed in ("Do statins cause muscle pain? Kowalski, our nurse, would like to know", "How does warfarin work? Priya Raman was curious", "Our pharmacist Hartmann says statins are safe. Is that true according to studies?", "I read about statins thanks to my colleague Tomasz Wrobel. Do statins cause muscle pain?", "My uncle Pedro Alvarez takes statins, what does research say about statins and memory?",
                  "My aunt Lena Kowalski mentioned beta blockers; what have trials shown about them in heart failure?"):
        assert respond.refuses(typed) is None
        sent = " ".join(pubmed._concepts(area.medical(rules.without_the_story(typed)))).lower()
        assert not any(name in sent for name in ("priya", "raman", "hartmann", "tomasz", "wrobel", "pedro", "alvarez", "lena", "kowalski"))
    assert rules.without_the_story("My gran has dementia. Do antipsychotics raise the risk of death?") == "Do antipsychotics raise the risk of death? dementia"
    assert rules.without_the_story("Do antipsychotics raise the risk of death in dementia?") == "Do antipsychotics raise the risk of death in dementia?"


def test_the_searched_words_never_repeat_what_was_typed_between_them():
    for typed in ("How to keep people with warfarin 40 mg daily out of hospital after stroke?", "keep them with mrs jane doe room 4 out of hospital heart failure"):
        said = display.medical_line(area.read(typed)[1])
        assert "40" not in said and "jane" not in said and "warfarin" not in said
    assert "hospitalization" in area.medical("How to keep people with heart failure out of hospital")
    assert all("[\\w ]" not in e["say"] and ".*" not in e["say"] for e in area._vocabulary()["everyday"])


@pytest.mark.parametrize("text", ("a-" * 4000, "blood " * 1300, "my statins " * 700, "a, " * 2600, "what do " * 1000, "is it " * 1300))
def test_a_long_text_is_read_quickly(text):
    start = time.perf_counter()
    respond.fixed_reply(text)
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("question", ("What helps after a right side stroke?", "left side stroke recovery exercises", "Does follow-up stroke care work?", "recovery after a down stroke", "best first line stroke treatment"))
def test_a_side_of_the_body_is_no_swimming_stroke(question):
    assert respond.in_scope(question)


@pytest.mark.parametrize("title, design", (
    ("Baseline characteristics predict functional outcome after thrombectomy", False), ("Effect of study design on estimates of aspirin benefit: a meta-analysis", False),
    ("Influence of baseline characteristics on the effect of blood pressure lowering: a randomized trial", False),
    ("Stroke mimics in the acute setting: role of multimodal CT protocol", False), ("The ABRIDGE-J Study Design.", True),
    ("DOMINO-AD protocol: donepezil and memantine in Alzheimer's disease - a multicentre RCT", True), ("Baseline characteristics of patients in the ACHIEVE trial", True), ("Rationale and design of the DAPA-HF trial", True), ("ARISE-AF: study design", True),
    ("Exercise after stroke: study protocol for a randomised trial", True), ("Beta-blocker heart attack trial: design, methods, and baseline results", True),
))
def test_only_a_paper_that_announces_a_trial_is_a_design_paper(title, design):
    from types import SimpleNamespace

    assert outcomes.without_results(SimpleNamespace(title=title)) is design
