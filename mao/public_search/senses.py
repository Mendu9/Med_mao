"""The other senses of the area's words: a swimming stroke, a heart emoji, a bicycle valve, a laptop's sleep mode
(search 1.2).

`plain` takes such a use out of a question before the question's area is read. A word is taken out only beside the words
that give it the other sense, or anywhere in a question with such a word and none about people's health, so "Does swimming
help after a stroke?" keeps its stroke; whatever else the question names still counts. A closed list, no model.
"""
from __future__ import annotations

import re

_A = r"(?:(?:a|an|the|my|your|his|her|their|our|some|this|that|one|each|every|per)\s+)"
_SPORT = r"(?:swimming|golf|tennis|rowing|paddling|canoeing|kayaking|badminton|squash|table\s+tennis|snooker|billiards|cricket|hockey|croquet|mini\s*golf|putting)"
_ART = (r"(?:painting|drawing|calligraphy|kanji|hanzi|illustrator|photoshop|figma|css|svg|canvas|inkscape|procreate|sketching|lettering|watercolou?r|"
        r"handwriting|oil\s+paint(?:ing)?|(?:chinese|japanese)\s+characters?)")
_DEVICE = r"(?:laptop|computer|pc|mac(?:book)?|phone|iphone|ipad|tablet|monitor|screen|display|console|playstation|xbox|ps[45]|kindle|printer|windows(?:\s+1[01])?|tv|hard\s+drive|server)"
_MACHINE = (r"(?:bicycle|bike|tyres?|tires?|inner\s+tube|engine|radiators?|gas|tap|faucet|pipes?|plumb\w*|boiler|trumpet|trombone|tuba|cornet|toilet|"
            r"garden|hose|steam|cylinder|compressor|car|motorbike|motorcycle|sprinkler|irrigation|washing\s+machine|shower|sink|aquarium|scuba|pump|"
            r"exhaust|solenoid|schrader|presta|water\s+(?:heater|main|tank))")
_SENSES = re.compile("|".join((
    # strokes of sport, art, engines, luck and the clock
    rf"\b(?:{_SPORT}|{_ART}|swim|backstroke|breaststroke|brush|paint|pen|pencil|key|butterfly|freestyle|crawl|breast|paddle|oar|piston|finger|racket|racquet|"
    r"forehand|backhand|ground|penalty|vector|outer|inner|border|text)[\s-]*strokes?\b(?!\s+(?:patients?|survivors?|risk|rehab\w*|after|before|symptoms?))",
    r"\b(?:back|side)strokes?\b",
    rf"\bstrokes?\s+(?:in|for|of|on|per|with)\s+{_A}?(?:(?:round|game)\s+of\s+)?(?:\w+\s+)?(?:{_SPORT}|{_ART}|brush|pen|pencil|hole|letter)\b",
    r"\bstrokes?\s+(?:of\s+(?:luck|genius|midnight|fortune|the\s+(?:clock|pen|brush|whip|oar|cane)|a\s+(?:pen|brush|clock))|engines?|play|index|gained|width|"
    r"colou?r|order|weight|thickness|style)\b",
    r"\b(?:two|four|2|4)[\s-]*strokes?(?=\s*(?:engines?|motors?|oil|bikes?|motorbikes?|motorcycles?|scooters?|fuel|cycle|diesel|outboard|petrol|mix\w*|"
    r"lawn\s*mowers?|chain\s*saws?|or\b|vs\b|versus\b))|\b[24]-?strokes?\b",
    rf"\bstrok(?:e|es|ing)\s+{_A}(?:\w+\s+)?(?:cat|dog|horse|kitten|puppy|rabbit|hamster|guinea\s+pig|bird|pet|parrot|beard|chin|ego|hair|fur)s?\b",
    rf"\b(?:perfect|improve|learn|change|fix|practi[cs]e)\s+{_A}(?:\w+\s+)?strokes?\s+(?:in|for|at)\s+{_SPORT}",
    # hearts drawn, typed, played and spoken of
    r"\bhearts?[\s-]+(?:emojis?|emoticons?|symbols?|icons?|shaped?|stickers?|tattoos?|necklaces?|pendants?|lockets?|button|cookies?|cakes?|balloons?|"
    r"stencils?|throb\w*|strings|felt|land|break\w*|broken|to\s+heart|of\s+(?:gold|stone|an?\s+(?:artichoke|lettuce|palm|cabbage|city|lion|house|village)|the\s+(?:city|matter|country|town|ocean|sea|forest|story)|"
    r"darkness|glass|palm|oak))\b",
    r"\b(?:draw|drawing|paint|sketch|fold|knit|crochet|sew|carve|doodle|cut\s+out|type|insert|text|send|make|bake|origami)\s+(?:a|an|the|some|my)?\s*(?:\w+\s+)?"
    r"hearts?\b(?=\s*(?:$|[?.!,]|(?:in|with|on|out|from|for|using|by|shape|emoji|and)\b))(?!\s+(?:disease|attack|failure))",
    r"\b(?:by\s+heart|broken?\s+heart(?:ed)?|break\w*\s+(?:my|his|her|your|their|someone\s*s?|a)\s+heart|(?:queen|king|jack|ace|ten|two)\s+of\s+hearts|play\w*\s+hearts|"
    r"(?:artichoke|palm|celery|lettuce|chicken|love|candy|paper|chocolate|beef|lamb)\s+hearts?|heart'?s\s+desire|(?:follow|win|steal|pour|wear)\w*\s+(?:my|your|his|her|their|out\s+my)\s+heart)\b",
    # machines
    rf"\bvalves?\b(?=(?:\W+\w+){{0,8}}?\W+{_MACHINE}\b)|\bvalve\s+(?:index|corporation|games?|software|steam|company|amplifiers?|radio|trombone)\b|\b(?:thermostatic|ball|gate|check|needle|"
    r"butterfly|shut[\s-]*off|relief|stop|float|globe|expansion|steam|gas|water|tyre|tire|bike|bicycle|engine|radiator|exhaust|intake)\s+valves?\b(?!\s+(?:prosthes\w*|replacement))",
    # sleeping machines and things
    rf"\bsleep[\s-]+(?:mode|timer|button|settings?|state|command|function|screen|statement)\b|\b(?:put|wake|send|stop|keep|prevent)\w*\s+{_A}?(?:\w+\s+)?{_DEVICE}\s+(?:\w+\s+)?(?:to\s+|from\s+|into\s+|in\s+|going\s+to\s+)*sleep(?:ing)?\b",
    rf"\b{_DEVICE}\s+(?:\w+\s+){{0,3}}?(?:go(?:es|ing)?\s+to|wake\w*\s+(?:up\s+)?from|enter\w*|stuck\s+in|in)\s+sleep\b(?!\s+(?:problems?|quality|disorders?|loss))|"
    r"\bsleepers?\s+(?:trains?|cars?|cells?|hits?|sofas?|agents?|service)\b|\bsleep(?:ing\s+(?:bags?|pads?|mats?|beauty|policeman|car|dogs?|partner|train|giant)|over\w*|\s*wear|\s+sort)\b|\b(?:thread|time|bash|python|java)[\s.]*sleep\b",
    # the rest
    r"\bbrain[\s-]*(?:storm\w*|teasers?|child|power|wave\s+idea|drain|rot|box)\b|\bbrain\s+of\s+(?:the|a|an)\s+(?:operation|computer|car|robot|system|team|machine)\b",
    r"\b(?:great|economic|tropical|post[\s-]*war|global|financial|world|deep|1930s?)\s+depression\b(?!\s+(?:symptoms?|treatment))|\bdepression\s+(?:era|of\s+the\s+1930s|glass|cake)\b|"
    r"\bdepress(?:ing|ed)?\s+(?:the|a)\s+(?:clutch|button|pedal|keys?|lever|brake|plunger|switch)\b",
    r"\bvascular\s+plants?\b|\barterial\s+(?:roads?|streets?|routes?|highways?)\b|\btraffic\s+arter\w+|\bvertigo\s+(?:film|movie|comics?)\b|\bhitchcock\w*(?:\W+\w+){0,3}?\W+vertigo\b|"
    r"\bvertigo(?:\W+\w+){0,4}?\W+(?:hitchcock|film|movie|u2)\b|\bearth\s*(?:quake)?\s+tremors?\b|\btremors?(?:\W+\w+){0,4}?\W+(?:earthquakes?|volcano\w*|film|movie)\b|\banalysis\s+paralysis\b|"
    r"\b(?:clotted|clot\w*)\s+cream\b|\bfaint(?:er|est)?\s+(?:lines?|lights?|stars?|signals?|smell|sound|marks?|ink|print|praise|pencil)\b|\bseizures?\s+of\s+(?:property|assets|goods|power|drugs|evidence)\b|"
    r"\b(?:asset|property|drug|police|customs)\s+seizures?\b|\bstent(?:or\w*|s?\s+in\s+(?:prison|office))\b|\bheadache\s+(?:to\s+(?:set\s+up|install|fix)|for\s+(?:the\s+)?(?:government|company|developers))\b",
)), re.IGNORECASE)


#: The same words anywhere in a question with a word of the other sense and none that speaks of people's health.
_ELSEWHERE = tuple((re.compile(rf"\b(?:{word})\b", re.IGNORECASE), re.compile(rf"\b(?:{beside})\b", re.IGNORECASE)) for word, beside in (
    (r"strokes?", r"engines?|motors?|golf\w*|pool|laps?|backstroke|breaststroke|bogey|birdie|par|putt\w*|swim\w*|tennis|row(?:ing|er)|backhand|forehand|paint\w*|brush\w*|calligraph\w*|pen|pencil|keyboards?|"
                  r"illustrator|photoshop|css|svg|canvas|kanji|lawn\s*mowers?|scooters?|mopeds?|chain\s*saws?|petrol|watercolou?rs?|clock"),
    (r"valves?", r"taps?|faucets?|kitchen|trumpets?|trombones?|tuba|horn|brass|bicycles?|bikes?|tyres?|tires?|engines?|cars?|radiators?|boilers?|plumb\w*|pipes?|gas|garden|toilet|"
                 r"shower|cartridge|steam|half[\s-]*life|games?|amp\w*|guitar|scuba|pressure\s+cooker|dishwasher|softener|washing\s+machine"),
    (r"sleep|sleeping", r"python|java\w*|bash|code|coding|program\w*|script|thread|function\s+do|laptops?\s+(?:to|into|from)|windows|linux|macos|console|bags?|tents?|camping"),
    (r"brains?", r"pinky|cartoon|film|movie|song|lyrics|zombies?|quiz|puzzles?|band|album|lego|minecraft|roblox"),
    (r"hearts?", r"card\s+games?|minecraft|zelda|sang|sings?|songs?|lyrics|album|band|film|movie|novel|emojis?|draw\w*|paint\w*|crochet\w*|knit\w*|origami|eclipse|valentine\w*|poems?|"
                 r"tattoos?|cookies?|paper|logo|keyboard|teams?|seasons?|football|striker|midfield\w*|goals?|photoshop|poker|roblox|pokemon|cards?|necklace"),
    (r"clots?|clotted|coagulat\w*", r"gravy|cream|milk|sauce|custard|jam|paint|glue|soup|cheese|curds?"),
    (r"tremors?|tremolo", r"guitars?|pedals?|amps?|earthquakes?|seismic|volcano\w*|films?|movies?|violin"),
    (r"depressions?", r"1920s|1930s|1929|econom\w*|stock\s+market|hurricane|cyclone|weather|meteorolog\w*|geolog\w*|roosevelt|land\s*scape|wall\s+street"),
    (r"vertigo", r"films?|movies?|hitchcock|u2|song|comics?|directed"), (r"memory", r"ram|video\s+editing|gaming|games?|gb|gigabytes?|mb|cards?|sticks?|laptop|computer|pc|phones?|iphone|android|java\w*|python|leaks?|foam|"
                                                                      r"mattress|pillow|usb|cache|gpu|console|windows|linux|lane|songs?|film"),
    (r"arter(?:y|ies|ial)", r"traffic|roads?|highways?|motorways?"), (r"paralys\w*", r"minecraft|pokemon|analysis|spell|dungeons"),
    (r"seizures?", r"assets?|police|customs|property|warrant|court|bailiff\w*"), (r"bypass(?:es)?", r"road|motorway|firewall|paywall|password|traffic|town|filter"),
    (r"veins?", r"marble|leaf|leaves|cheese|gold|granite|wood")))
_HEALTH = re.compile(r"\b(?:patients?|people|persons?|adults?|elderly|older|children|men|women|risks?|disease\w*|health\w*|treat\w*|therap\w*|rehab\w*|recover\w*|surviv\w*|symptoms?|doctors?|"
                     r"hospitals?|diagnos\w*|stud(?:y|ies)|trials?|evidence|research|affect\w*|effects?\s+(?:of|on)|improves?|players?|athletes?|swimmers?|golfers?|common|hemisphere|neglect|causes?|linked|associat\w*|likely|chances?|prevent\w*|reduc\w*|attacks?|failure|brain\s+(?:health|damage|injur\w*)|blood|pain|"
                     r"after\s+(?:a|an|my|the|having)\s+(?:\w+\s+)?stroke|(?:had|having|have|has|suffered)\s+a\s+(?:\w+\s+)?stroke|medic\w*|clinical|cognit\w*|dementia|safe\s+(?:for|with|after)|"
                     r"mortality|quality|problems?|disorders?|insomnia|aortic|mitral|prosthe\w*)\b", re.IGNORECASE)


def plain(query: str) -> str:
    """*query* without the area's words where they are used in another sense."""
    text = _SENSES.sub(" ", query)
    if _HEALTH.search(text):
        return text
    for word, beside in _ELSEWHERE:
        if beside.search(query):
            text = word.sub(" ", text)
    return text
