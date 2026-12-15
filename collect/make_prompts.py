"""Prompt sheets for the real-world test set: writers copy these lines by hand, so the
transcripts are known in advance. Original sentences (no IAM/LOB text), NFC-normalized."""

import json
import unicodedata
from pathlib import Path

IAM = set(" !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
HINDI = set(
    "-ँंःअआइईउऊऋऌऍऎएऐऑऒओऔकखगघङचछजझञटठडढणतथदधनऩपफबभमयरऱलळऴवशषसह़ऽािीुूृॄॅेैॉॊोौ्ॐ॒॑॓॔ॠॢ।॥०१२३४५६७८९॰ॱॲॻॼॽॾ"
) | {" "}

SHEETS = {
    "EN-1": (
        "English · everyday",
        [
            "The kettle clicked off just as the rain started against the window.",
            "Remind me to call the landlord about the leaking kitchen tap tomorrow.",
            "We missed the last bus, so we walked home along the river path.",
            "Her notes were neat on Monday and barely readable by Friday.",
            "Bring two notebooks, a charger and something warm for the evening.",
            "The meeting moved to the small room on the third floor.",
            "He swore the recipe needed more garlic, and he was right.",
            "Most of the plants survived the winter except the basil.",
            "Please sign both copies and keep the yellow one for your records.",
            "I wrote the address on my hand because I had no paper.",
            "The library closes early on public holidays, so plan ahead.",
            "Nobody noticed the clock had stopped until lunch was already cold.",
        ],
    ),
    "EN-2": (
        "English · numbers, dates, punctuation",
        [
            "Invoice #4471 is due on 15/03/2027, total 1,238.50 dollars incl. tax.",
            "Call me at 917-555-0148 between 9:30 am and 6:15 pm.",
            "Room 12B, 4th floor, 221 West 58th Street, New York, NY 10019.",
            "Mix 2 cups flour, 1/2 tsp salt and 250 ml of warm water.",
            "The train leaves at 07:42 from platform 3; arrive by 07:30.",
            "Score: 3-1 after 90 mins (+4 added). Attendance: 18,250.",
            "Order 6 pens at Rs. 45 each, total Rs. 270 plus 18 per cent GST.",
            "Q3 revenue rose 12.5 per cent to 4.8 million; costs fell slightly.",
            '"Is it 10 or 100?" she asked. "Check page 37, line 2."',
            "Version 2.0.1 fixed bugs #12, #19 and #204 (see notes).",
            "Temperature: minus 4 at 6 am, rising to 11 degrees by noon.",
            "Flight AI-102 departs 23:55; gate C14; seat 31K.",
        ],
    ),
    "EN-3": (
        "English · capitals and names",
        [
            "PLEASE DO NOT LEAVE BAGS UNATTENDED ON THE PLATFORM.",
            "MEET ME OUTSIDE THE BAKERY AT HALF PAST FOUR.",
            "KEEP REFRIGERATED AND USE WITHIN THREE DAYS OF OPENING.",
            "Dear Ms. Okafor, thank you for the quick reply on Tuesday.",
            "Priya, Mateo and Lukas booked the cabin near Lake Tahoe.",
            "FRAGILE: handle with care, this side UP.",
            "Notes from Dr. Fernandes: rest, fluids, NO running for a week.",
            "Shopping: MILK, eggs, spinach, BREAD, lemons, rice.",
            "The NASA and UNESCO reports arrived before the WHO summary.",
            "Happy Birthday, Grandpa Ravi! Love from all of us in Leeds.",
            "WARNING: WET FLOOR. Use the side entrance until Monday.",
            "Captain Haddad thanked the crew from Oslo, Lagos and Pune.",
        ],
    ),
    "EN-4": (
        "English · rare letters, hyphens, apostrophes",
        [
            "The quiet zebra jumped over six bright yellow kayaks.",
            "A jazz quartet played by the fjord while frozen kiwis waited.",
            "Don't forget: it's the neighbours' turn to host, not ours.",
            "Well-known, long-term, self-employed and up-to-date are hyphenated.",
            "Extraordinarily, the uncharacteristically quiet committee agreed quickly.",
            "Box six quirky gadgets, wrap the vintage jukebox and fix the zip.",
            "Whichever way you look at it, the queue wasn't moving.",
            "Pack the khaki jacket, the wax jar and the squeaky oxford shoes.",
            "She'd've finished, but the Wi-Fi kept dropping every few minutes.",
            "Equivalently, quizzical jinxes rarely vex a mythical sphinx.",
            "The knight's kingdom spanned rugged hills and quiet marshes.",
            "Mix-ups happen; just jot down what you saw, word for word.",
        ],
    ),
    "HI-1": (
        "Hindi · everyday",
        [
            "आज सुबह से बारिश हो रही है इसलिए हम घर पर ही रहेंगे।",
            "माँ ने कहा कि शाम को बाज़ार से सब्ज़ी लेकर आना।",
            "मेरी किताब मेज़ पर रखी है ज़रा उसे यहाँ ला दो।",
            "कल रात हमने छत पर बैठकर तारे गिने।",
            "रेलगाड़ी समय पर पहुँची पर स्टेशन पर बहुत भीड़ थी।",
            "दादी हर रविवार को गरम पराठे बनाती हैं।",
            "बच्चों ने बगीचे में आम का पेड़ लगाया।",
            "पानी की बोतल भरकर बैग में रख लेना।",
            "उसने चिट्ठी में अपने गाँव का हाल लिखा।",
            "दुकान दस बजे खुलती है और रात नौ बजे बंद होती है।",
            "हमें परीक्षा से पहले पूरा पाठ दोबारा पढ़ना चाहिए।",
            "खिड़की खोल दो कमरे में बहुत गर्मी है।",
        ],
    ),
    "HI-2": (
        "Hindi · conjuncts and vowel signs",
        [
            "क्षमा करें आपका प्रश्न मैं ठीक से समझ नहीं पाया।",
            "विद्यार्थियों ने विज्ञान प्रदर्शनी में अद्भुत यंत्र बनाए।",
            "श्रीमती शर्मा ने स्वतंत्रता दिवस पर भाषण दिया।",
            "राष्ट्रीय पुस्तकालय में दुर्लभ ग्रंथों का संग्रह है।",
            "कृपया अपना पत्र स्पष्ट अक्षरों में लिखें।",
            "उत्तराखंड की पहाड़ियों में ठंडी हवा चल रही थी।",
            "मित्रता में विश्वास सबसे महत्त्वपूर्ण होता है।",
            "संस्कृत और हिंदी में कई शब्द समान हैं।",
            "प्रधानाचार्य ने छात्रों को अनुशासन का महत्त्व बताया।",
            "त्योहारों में घर दीपों और फूलों से सजाया जाता है।",
            "ऋषि ने शिष्य को धैर्य और कर्म का पाठ पढ़ाया।",
            "डॉक्टर ने दवा दिन में दो बार लेने की सलाह दी।",
        ],
    ),
    "HI-3": (
        "Hindi · numbers and dates",
        [
            "मेरा फ़ोन नंबर १२३४५ ६७८९० है शाम छह बजे के बाद फ़ोन करें।",
            "बैठक १२ मार्च २०२७ को सुबह साढ़े दस बजे होगी।",
            "एक किलो चावल ६४ रुपये और आधा किलो दाल ५८ रुपये।",
            "कमरा नंबर २०४ दूसरी मंज़िल गांधी नगर पुणे ४११००१।",
            "ट्रेन संख्या 12951 प्लेटफ़ॉर्म 5 से रवाना होगी।",
            "कक्षा में ३५ छात्र और ४ अध्यापक उपस्थित थे।",
            "बिल की कुल राशि 1,250 रुपये है, जिसमें 18% कर शामिल है।",
            "मैच में भारत ने 287 रन बनाए और 6 विकेट से जीता।",
            "पानी १०० डिग्री पर उबलता है और ० डिग्री पर जमता है।",
            "मेरी बस 7:15 पर आती है, इसलिए मैं 7 बजे निकलता हूँ।",
            "सन् १९४७ में भारत को स्वतंत्रता मिली।",
            "इस साल गेहूँ की पैदावार १२ प्रतिशत बढ़ी।",
        ],
    ),
    "HI-4": (
        "Hindi · nukta, chandrabindu, everyday Hinglish",
        [
            "ज़िंदगी में हर दिन कुछ नया सीखने का मौक़ा मिलता है।",
            "मैंने फिर से laptop का charger खो दिया।",
            "फ़रवरी में फ़िल्म देखने हम दोस्तों के साथ गए।",
            "सड़क के किनारे पेड़ों की छाँव में ठेले वाले खड़े थे।",
            "वह चाँद की ओर देखकर धीरे से मुस्कुराई।",
            "ढोलक की आवाज़ सुनकर बच्चे नाचने लगे।",
            "Email भेजने से पहले subject ज़रूर लिख देना।",
            "ग़लती सबसे होती है बस उससे सीखना ज़रूरी है।",
            "हमारी meeting अब Monday को 3 बजे होगी।",
            "झील के पास ऊँचे पहाड़ों पर बर्फ़ जमी थी।",
            "औरतों ने आँगन में रंगोली बनाई और दिए जलाए।",
            "ऐसा लगता है कि आज शाम ओले पड़ सकते हैं।",
        ],
    ),
}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sheet, (_title, lines) in SHEETS.items():
        lang = "en" if sheet.startswith("EN") else "hi"
        for n, text in enumerate(lines, 1):
            text = unicodedata.normalize("NFC", text)
            charset = IAM if lang == "en" else HINDI
            outside = sorted(set(text) - charset)
            rows.append(
                {
                    "id": f"{sheet}-{n:02d}",
                    "sheet": sheet,
                    "line": n,
                    "lang": lang,
                    "text": text,
                    "in_charset": not outside,
                    "outside_charset": "".join(outside),
                }
            )
    with open(out / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    n_out = sum(not r["in_charset"] for r in rows)
    print(f"{len(rows)} lines, {n_out} use characters the current model can't output")
    for r in rows:
        if not r["in_charset"]:
            print(" ", r["id"], repr(r["outside_charset"]))


if __name__ == "__main__":
    main(Path(__file__).parent)
