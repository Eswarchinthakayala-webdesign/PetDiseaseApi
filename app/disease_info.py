"""
Comprehensive disease information database for pet conditions.
Maps disease names (from the YOLOv8 classification model classes) to detailed
metadata including description, treatment, severity, and prevention tips.

All 22 disease categories from the dataset are covered:
  - Dental Disease in Cat / Dog
  - Distemper in Dog
  - Ear Mites in Cat
  - Eye Infection in Cat / Dog
  - Feline Leukemia
  - Feline Panleukopenia
  - Fungal Infection in Cat / Dog
  - Hot Spots in Dog
  - Kennel Cough in Dog
  - Mange in Dog
  - Parvovirus in Dog
  - Ringworm in Cat
  - Scabies in Cat
  - Skin Allergy in Cat / Dog
  - Tick Infestation in Dog
  - Urinary Tract Infection in Cat
  - Worm Infection in Cat / Dog
"""

DISEASE_INFO = {
    # ── Dental Diseases ────────────────────────────────────────────────────────
    "dental disease in cat": {
        "description": (
            "Dental disease in cats includes gingivitis, periodontal disease, and tooth resorption. "
            "Signs include bad breath, difficulty eating, drooling, red or swollen gums, and loose "
            "or missing teeth. Up to 70% of cats develop dental disease by age 3."
        ),
        "treatment": (
            "Professional dental cleaning under anesthesia, tooth extractions if needed, "
            "antibiotics for infections, pain management, and at-home dental care including "
            "special dental diets and water additives. Regular veterinary dental check-ups are essential."
        ),
        "severity": "high",
        "prevention": (
            "Regular tooth brushing with pet-safe toothpaste, dental treats and toys, "
            "annual veterinary dental exams, and dental-formulated diets to reduce plaque buildup."
        ),
    },
    "dental disease in dog": {
        "description": (
            "Dental disease in dogs includes periodontal disease, broken teeth, and oral infections. "
            "Symptoms include bad breath, yellow/brown tartar on teeth, red gums, pawing at the mouth, "
            "difficulty chewing, and excessive drooling. It affects over 80% of dogs by age 3."
        ),
        "treatment": (
            "Professional veterinary dental cleaning, extractions of severely damaged teeth, "
            "antibiotic therapy for infections, anti-inflammatory medications, and establishment "
            "of a regular home dental care routine."
        ),
        "severity": "high",
        "prevention": (
            "Daily tooth brushing, dental chews and toys, regular professional cleanings, "
            "dental-formulated dog food, and yearly oral health examinations."
        ),
    },

    # ── Distemper ──────────────────────────────────────────────────────────────
    "distemper in dog": {
        "description": (
            "Canine distemper is a highly contagious and potentially fatal viral disease affecting "
            "the respiratory, gastrointestinal, and nervous systems. Symptoms include fever, nasal "
            "discharge, coughing, lethargy, vomiting, diarrhea, and in later stages, seizures, "
            "twitching, and paralysis."
        ),
        "treatment": (
            "There is no specific cure for distemper. Treatment is supportive and includes IV fluids "
            "to prevent dehydration, anti-nausea medications, anticonvulsants for seizures, antibiotics "
            "for secondary bacterial infections, and nutritional support. Hospitalization is often required."
        ),
        "severity": "critical",
        "prevention": (
            "Vaccination is the most effective prevention — puppies should receive the distemper "
            "vaccine series starting at 6-8 weeks of age. Avoid contact with infected animals, "
            "and keep unvaccinated dogs away from wildlife (raccoons, foxes, skunks)."
        ),
    },

    # ── Ear Mites ─────────────────────────────────────────────────────────────
    "ear mites in cat": {
        "description": (
            "Ear mites (Otodectes cynotis) are tiny parasites that live in the ear canal of cats. "
            "They cause intense itching, dark brown/black crusty discharge, head shaking, ear "
            "scratching, and can lead to secondary bacterial or yeast infections. They are highly "
            "contagious between animals."
        ),
        "treatment": (
            "Veterinary-prescribed ear drops or topical anti-parasitic medications (selamectin, "
            "moxidectin), thorough ear cleaning, and treatment of all pets in the household. "
            "In severe cases, antibiotics may be needed for secondary infections."
        ),
        "severity": "medium",
        "prevention": (
            "Regular ear inspections and cleaning, monthly parasite prevention treatments, "
            "isolating new pets until checked by a vet, and keeping living areas clean."
        ),
    },

    # ── Eye Infections ────────────────────────────────────────────────────────
    "eye infection in cat": {
        "description": (
            "Eye infections in cats can be caused by bacteria, viruses (feline herpesvirus, "
            "calicivirus), or fungi. Symptoms include redness, swelling, discharge (clear, yellow, "
            "or green), squinting, excessive tearing, and cloudiness of the eye. Left untreated, "
            "they can cause permanent vision damage."
        ),
        "treatment": (
            "Antibiotic or antiviral eye drops/ointments prescribed by a veterinarian, oral "
            "antibiotics for severe cases, anti-inflammatory medications, and keeping the eye "
            "area clean. L-lysine supplements may be recommended for viral infections."
        ),
        "severity": "high",
        "prevention": (
            "Keep vaccinations up to date, minimize stress, maintain a clean environment, "
            "avoid contact with infected animals, and seek prompt treatment for any eye changes."
        ),
    },
    "eye infection in dog": {
        "description": (
            "Eye infections in dogs can result from bacteria, viruses, allergies, or foreign "
            "objects. Signs include red or bloodshot eyes, discharge, swelling, pawing at the eye, "
            "excessive blinking, and sensitivity to light. Certain breeds with prominent eyes are "
            "more susceptible."
        ),
        "treatment": (
            "Veterinary-prescribed antibiotic or medicated eye drops, warm compresses to clean "
            "discharge, anti-inflammatory medications, and an Elizabethan collar to prevent "
            "rubbing. Surgery may be required for severe cases or blocked tear ducts."
        ),
        "severity": "high",
        "prevention": (
            "Keep your dog's face clean, trim hair around the eyes, avoid letting dogs stick "
            "their head out of car windows, treat allergies promptly, and schedule regular vet visits."
        ),
    },

    # ── Feline Leukemia ───────────────────────────────────────────────────────
    "feline leukemia": {
        "description": (
            "Feline Leukemia Virus (FeLV) is a retrovirus that weakens the immune system and "
            "can cause cancer (lymphoma, leukemia). It is spread through saliva, nasal secretions, "
            "urine, and feces. Symptoms include weight loss, poor coat, fever, pale gums, diarrhea, "
            "and recurrent infections."
        ),
        "treatment": (
            "There is no cure for FeLV. Treatment focuses on managing symptoms and secondary "
            "infections with antibiotics, anti-inflammatory drugs, blood transfusions for anemia, "
            "and chemotherapy for associated cancers. Supportive care and a stress-free indoor "
            "environment are critical."
        ),
        "severity": "critical",
        "prevention": (
            "Vaccination (especially for at-risk cats), keeping cats indoors, testing new cats "
            "before introducing them to the household, and avoiding contact with infected cats."
        ),
    },

    # ── Feline Panleukopenia ──────────────────────────────────────────────────
    "feline panleukopenia": {
        "description": (
            "Feline panleukopenia (feline distemper / feline parvovirus) is a highly contagious "
            "and often fatal viral disease. It attacks rapidly dividing cells in the bone marrow, "
            "intestines, and lymph tissue. Symptoms include severe vomiting, bloody diarrhea, "
            "dehydration, high fever, lethargy, and a dangerously low white blood cell count."
        ),
        "treatment": (
            "Aggressive supportive care: IV fluids for dehydration, anti-nausea and anti-diarrhea "
            "medications, antibiotics for secondary infections, nutritional support, and blood "
            "transfusions if needed. Hospitalization with isolation is usually required."
        ),
        "severity": "critical",
        "prevention": (
            "Vaccination is highly effective — kittens should be vaccinated starting at 6-8 weeks. "
            "Disinfect the environment (the virus is very hardy), quarantine new cats, and avoid "
            "contact with potentially infected animals."
        ),
    },

    # ── Fungal Infections ─────────────────────────────────────────────────────
    "fungal infection in cat": {
        "description": (
            "Fungal infections in cats can be caused by ringworm (dermatophytes), yeast (Malassezia), "
            "or systemic fungi (histoplasmosis, blastomycosis). Symptoms include circular patches "
            "of hair loss, scaly or crusty skin, itching, redness, and sometimes a musty odor."
        ),
        "treatment": (
            "Topical antifungal creams or shampoos (miconazole, ketoconazole), oral antifungal "
            "medications (itraconazole, griseofulvin) for systemic infections, and thorough "
            "environmental decontamination. Treatment may last 4-8 weeks or longer."
        ),
        "severity": "medium",
        "prevention": (
            "Maintain good hygiene, keep your cat's living areas clean and dry, isolate infected "
            "pets, regularly clean bedding and grooming tools, and wash hands after handling animals."
        ),
    },
    "fungal infection in dog": {
        "description": (
            "Fungal infections in dogs can range from superficial skin infections (ringworm, yeast) "
            "to serious systemic infections (valley fever, blastomycosis). Symptoms include itching, "
            "hair loss, redness, crusty/scaly skin, ear infections, and in systemic cases, cough, "
            "fever, and weight loss."
        ),
        "treatment": (
            "Topical antifungal medications, medicated shampoos, oral antifungals (fluconazole, "
            "itraconazole) for deeper infections, and addressing underlying immune issues. "
            "Systemic infections may require months of treatment."
        ),
        "severity": "medium",
        "prevention": (
            "Keep your dog dry and clean, avoid areas with known fungal exposure (bird roosts, "
            "soil), maintain a strong immune system through proper nutrition, and promptly treat "
            "any skin issues."
        ),
    },

    # ── Hot Spots ─────────────────────────────────────────────────────────────
    "hot spots in dog": {
        "description": (
            "Hot spots (acute moist dermatitis) are red, moist, hot, and extremely irritated "
            "skin lesions that appear suddenly and can spread rapidly. They are often triggered "
            "by allergies, insect bites, poor grooming, or underlying skin infections."
        ),
        "treatment": (
            "Clip hair around the affected area, cleanse with a gentle antiseptic (chlorhexidine), "
            "apply topical antibiotics and corticosteroid sprays, use an Elizabethan collar to "
            "prevent licking, and address the underlying trigger (allergies, fleas, etc.)."
        ),
        "severity": "medium",
        "prevention": (
            "Regular grooming (especially for long-haired breeds), prompt flea and parasite control, "
            "keeping your dog dry after swimming or bathing, managing allergies, and addressing "
            "anxiety or compulsive licking behaviors."
        ),
    },

    # ── Kennel Cough ──────────────────────────────────────────────────────────
    "kennel cough in dog": {
        "description": (
            "Kennel cough (infectious tracheobronchitis) is a highly contagious respiratory infection "
            "caused by Bordetella bronchiseptica and parainfluenza virus. Symptoms include a distinctive "
            "dry, honking cough, retching, nasal discharge, sneezing, lethargy, and occasionally fever."
        ),
        "treatment": (
            "Mild cases resolve on their own in 1-2 weeks with rest. Cough suppressants, "
            "anti-inflammatory medications, and honey can soothe symptoms. Antibiotics are "
            "prescribed for severe cases or secondary infections. Keep the dog isolated from others."
        ),
        "severity": "medium",
        "prevention": (
            "Bordetella vaccination (especially before boarding/daycare), avoiding crowded dog areas "
            "during outbreaks, good ventilation in kennels, and keeping your dog's immune system "
            "strong with proper nutrition."
        ),
    },

    # ── Mange ─────────────────────────────────────────────────────────────────
    "mange in dog": {
        "description": (
            "Mange in dogs is caused by parasitic mites. Sarcoptic mange (scabies) is highly "
            "contagious and causes intense itching, hair loss, and crusty skin. Demodectic mange "
            "causes patchy hair loss and is often linked to immune deficiencies. Both can lead "
            "to secondary bacterial infections."
        ),
        "treatment": (
            "Veterinary-prescribed treatments include medicated dips (amitraz), oral medications "
            "(ivermectin, milbemycin), topical treatments (selamectin), medicated baths, and "
            "antibiotics for secondary infections. Multiple treatments over several weeks are "
            "usually necessary."
        ),
        "severity": "high",
        "prevention": (
            "Regular parasite prevention, keep your dog's living area clean, avoid contact "
            "with infected animals, maintain good nutrition for a strong immune system, and "
            "schedule regular vet check-ups."
        ),
    },

    # ── Parvovirus ────────────────────────────────────────────────────────────
    "parvovirus in dog": {
        "description": (
            "Canine parvovirus (parvo) is a highly contagious and potentially fatal viral disease "
            "that attacks rapidly dividing cells in the intestines and bone marrow. Symptoms include "
            "severe bloody diarrhea, vomiting, extreme lethargy, loss of appetite, fever, and "
            "life-threatening dehydration. Puppies are most vulnerable."
        ),
        "treatment": (
            "Immediate veterinary hospitalization with aggressive IV fluid therapy, anti-nausea "
            "medications, antibiotics for secondary infections, nutritional support, and "
            "electrolyte management. Early treatment dramatically improves survival rates "
            "(from 10% to 90%)."
        ),
        "severity": "critical",
        "prevention": (
            "Vaccination is critical — puppies need a series starting at 6-8 weeks. Avoid areas "
            "frequented by unvaccinated dogs, disinfect with bleach (the virus is extremely hardy), "
            "and do not let unvaccinated puppies contact unknown dogs or contaminated environments."
        ),
    },

    # ── Ringworm ──────────────────────────────────────────────────────────────
    "ringworm in cat": {
        "description": (
            "Ringworm in cats is a fungal infection (not a worm) caused by dermatophytes. It "
            "creates circular patches of hair loss with red, scaly edges. It is highly contagious "
            "to other animals and humans (zoonotic). Long-haired cats and kittens are more susceptible."
        ),
        "treatment": (
            "Topical antifungal creams (miconazole, clotrimazole), oral antifungal medication "
            "(itraconazole, griseofulvin) for widespread cases, lime sulfur dips, and thorough "
            "environmental decontamination. Treatment typically lasts 6-8 weeks."
        ),
        "severity": "medium",
        "prevention": (
            "Maintain good hygiene, regularly clean and disinfect grooming tools and bedding, "
            "quarantine new or infected cats, wash hands after handling animals, and ensure "
            "good ventilation in multi-cat environments."
        ),
    },

    # ── Scabies ───────────────────────────────────────────────────────────────
    "scabies in cat": {
        "description": (
            "Scabies in cats (notoedric mange) is caused by Notoedres cati mites that burrow "
            "into the skin. It causes extreme itching, crusty/scaly skin, hair loss (especially "
            "on ears, face, and neck), and thickened skin. It is highly contagious to other cats."
        ),
        "treatment": (
            "Veterinary-prescribed antiparasitic treatments (selamectin/Revolution, ivermectin), "
            "medicated baths, antibiotics for secondary infections, and treatment of all cats "
            "in the household. Environmental cleaning is also important."
        ),
        "severity": "high",
        "prevention": (
            "Monthly parasite prevention treatments, avoid contact with stray or infected cats, "
            "keep living areas clean, quarantine new cats until examined by a vet, and maintain "
            "your cat's immune health."
        ),
    },

    # ── Skin Allergies ────────────────────────────────────────────────────────
    "skin allergy in cat": {
        "description": (
            "Skin allergies in cats can be caused by food, environmental allergens (pollen, dust "
            "mites, mold), or flea bites. Symptoms include excessive scratching, over-grooming, "
            "hair loss, red or bumpy skin (miliary dermatitis), scabs, and sometimes ear infections."
        ),
        "treatment": (
            "Identify and eliminate the allergen through elimination diets or allergy testing. "
            "Treatments include antihistamines, corticosteroids, immunotherapy (allergy shots), "
            "medicated shampoos, omega-3 fatty acid supplements, and strict flea control."
        ),
        "severity": "medium",
        "prevention": (
            "Year-round flea prevention, hypoallergenic diets if food allergy is suspected, "
            "air purifiers for environmental allergens, regular grooming, and prompt veterinary "
            "attention when symptoms first appear."
        ),
    },
    "skin allergy in dog": {
        "description": (
            "Skin allergies (allergic dermatitis) in dogs are one of the most common conditions. "
            "Types include atopic dermatitis (environmental), food allergies, and flea allergy "
            "dermatitis. Symptoms include itching, redness, hot spots, ear infections, licking "
            "paws, and recurring skin infections."
        ),
        "treatment": (
            "Allergy testing to identify triggers, antihistamines, Apoquel (oclacitinib), "
            "Cytopoint injections, corticosteroids for flare-ups, immunotherapy, medicated "
            "baths, omega-3 supplements, and specialized hypoallergenic diets."
        ),
        "severity": "medium",
        "prevention": (
            "Regular flea prevention, limited-ingredient diets for food-sensitive dogs, frequent "
            "bathing with hypoallergenic shampoos, wiping paws after walks, air purifiers, and "
            "regular vet visits for allergy management."
        ),
    },

    # ── Tick Infestation ──────────────────────────────────────────────────────
    "tick infestation in dog": {
        "description": (
            "Tick infestation occurs when parasitic ticks attach to a dog's skin to feed on blood. "
            "Ticks can transmit serious diseases including Lyme disease, ehrlichiosis, anaplasmosis, "
            "and Rocky Mountain spotted fever. Signs include visible ticks, redness, swelling, "
            "lethargy, fever, and joint pain."
        ),
        "treatment": (
            "Carefully remove ticks with fine-tipped tweezers (grasp close to skin, pull steadily), "
            "clean the bite area with antiseptic, apply tick prevention products, and monitor for "
            "symptoms of tick-borne diseases. Blood tests may be needed to check for infections."
        ),
        "severity": "high",
        "prevention": (
            "Year-round tick prevention products (collars, spot-on treatments, oral chewables), "
            "check your dog thoroughly after outdoor activities, keep grass trimmed, avoid wooded "
            "areas during peak tick season, and consider tick-repelling landscaping."
        ),
    },

    # ── Urinary Tract Infection ───────────────────────────────────────────────
    "urinary tract infection in cat": {
        "description": (
            "Urinary tract infections (UTIs) in cats cause frequent urination, straining to "
            "urinate, blood in urine, urinating outside the litter box, crying during urination, "
            "and excessive genital licking. Male cats are at risk of urethral blockage, which "
            "is a life-threatening emergency."
        ),
        "treatment": (
            "Antibiotics prescribed based on urine culture results, pain management, increased "
            "water intake (wet food, water fountains), prescription urinary diets, and stress "
            "reduction. Urethral blockage requires emergency catheterization."
        ),
        "severity": "high",
        "prevention": (
            "Provide fresh water at all times, feed wet food to increase water intake, maintain "
            "clean litter boxes (one per cat plus one extra), reduce stress, feed urinary health "
            "diets if recommended, and schedule regular vet check-ups."
        ),
    },

    # ── Worm Infections ──────────────────────────────────────────────────────
    "worm infection in cat": {
        "description": (
            "Worm infections in cats include roundworms, tapeworms, hookworms, and less commonly "
            "lungworms. Symptoms include vomiting, diarrhea, weight loss despite eating, pot-bellied "
            "appearance, visible worm segments in feces or around the anus, dull coat, and coughing "
            "(lungworms)."
        ),
        "treatment": (
            "Deworming medications prescribed by a veterinarian (pyrantel pamoate for roundworms, "
            "praziquantel for tapeworms, fenbendazole for various worms). Multiple treatments may "
            "be needed. Fecal tests confirm the type of worm for targeted treatment."
        ),
        "severity": "medium",
        "prevention": (
            "Regular deworming schedule (especially for outdoor cats), monthly parasite prevention "
            "products, flea control (fleas carry tapeworm larvae), keeping cats indoors when possible, "
            "and regular fecal testing at vet visits."
        ),
    },
    "worm infection in dog": {
        "description": (
            "Worm infections in dogs include roundworms, hookworms, whipworms, tapeworms, and "
            "heartworms. Symptoms vary but can include vomiting, diarrhea, weight loss, poor coat, "
            "pot-bellied appearance, scooting, visible worms in stool, anemia, and for heartworms, "
            "coughing and exercise intolerance."
        ),
        "treatment": (
            "Broad-spectrum dewormers (fenbendazole, pyrantel, praziquantel) for intestinal worms, "
            "heartworm treatment requires specialized veterinary care with melarsomine injections. "
            "Follow-up fecal tests to confirm treatment success."
        ),
        "severity": "medium",
        "prevention": (
            "Monthly heartworm and intestinal parasite prevention (Heartgard, Interceptor), "
            "pick up dog waste promptly, regular fecal testing, avoid areas with heavy animal "
            "traffic, and keep your dog on a leash to prevent scavenging."
        ),
    },
}


def get_disease_info(disease_name: str) -> dict:
    """
    Retrieve description, treatment, severity, and prevention info for a given disease.
    If not found, returns a generic response advising veterinary consultation.

    Matching is case-insensitive and whitespace-normalized.
    """
    disease_key = disease_name.lower().strip()
    return DISEASE_INFO.get(disease_key, {
        "description": (
            f"'{disease_name}' — detailed information is not currently available for this condition. "
            "The detected condition may require further veterinary analysis."
        ),
        "treatment": "Consult a veterinarian for proper diagnosis and a tailored treatment plan.",
        "severity": "unknown",
        "prevention": "Maintain regular veterinary check-ups and monitor your pet's health closely.",
    })


def get_all_diseases() -> list:
    """
    Return a list of all known diseases with their information.
    Useful for the /diseases endpoint.
    """
    diseases = []
    for name, info in DISEASE_INFO.items():
        diseases.append({
            "name": name,
            **info,
        })
    return diseases
