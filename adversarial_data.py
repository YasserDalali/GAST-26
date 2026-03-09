from typing import List, Dict, Any
from langchain_core.documents import Document


def inject_adversarial_data(
    queries: List[Dict[str, Any]], documents: List[Document]
) -> tuple[List[Dict[str, Any]], List[Document]]:
    """
    Injects data that is hard for semantic search but easy for lexical search.
    These typically involve:
    1. Exact ID matches (e.g., "Error Code 0x884")
    2. Made-up terms (e.g., "Glorp-7 vs Glorp-8")
    3. Acronyms or specific entity names.
    """
    print("Injecting adversarial (keyword-heavy) data...")

    adversarial_examples = [
        # Software Error Codes (semantically similar - all errors, lexically unique)
        {
            "id": "adv_1",
            "content": "Error 5053 indicates a database timeout after 30 seconds of inactivity.",
            "query": "What does Error 5053 indicate?",
        },
        {
            "id": "adv_2",
            "content": "Error 5054 indicates a connection refusal due to firewall blocking.",
            "query": "What does Error 5054 indicate?",
        },
        {
            "id": "adv_3",
            "content": "Error 5055 indicates a memory allocation failure in the heap.",
            "query": "What causes Error 5055?",
        },
        {
            "id": "adv_4",
            "content": "Exception 0x80070057 occurs when invalid parameters are passed to the API.",
            "query": "What causes Exception 0x80070057?",
        },
        {
            "id": "adv_5",
            "content": "Exception 0x80070005 occurs when there are insufficient access permissions.",
            "query": "When does Exception 0x80070005 occur?",
        },
        # Pharmaceutical Products (similar purposes, different codes)
        {
            "id": "adv_6",
            "content": "The drug Fexofenadine-180 is approved for adults with seasonal allergies.",
            "query": "Who is Fexofenadine-180 approved for?",
        },
        {
            "id": "adv_7",
            "content": "The drug Fexofenadine-60 is formulated for pediatric patients aged 6-11.",
            "query": "Who should take Fexofenadine-60?",
        },
        {
            "id": "adv_8",
            "content": "Cetirizine-HCL-10 should be taken once daily for chronic urticaria.",
            "query": "How often is Cetirizine-HCL-10 taken?",
        },
        {
            "id": "adv_9",
            "content": "Loratadine-D-12 combines antihistamine with pseudoephedrine for congestion.",
            "query": "What is in Loratadine-D-12?",
        },
        {
            "id": "adv_10",
            "content": "Montelukast-Sodium-10 is a leukotriene receptor antagonist taken at bedtime.",
            "query": "When should Montelukast-Sodium-10 be taken?",
        },
        # Corporate Policy Numbers (similar topics, different sections)
        {
            "id": "adv_11",
            "content": "Company policy 7.2.1.b states that remote work is allowed on Fridays only.",
            "query": "What does policy 7.2.1.b say?",
        },
        {
            "id": "adv_12",
            "content": "Company policy 7.2.1.c permits hybrid work schedules with manager approval.",
            "query": "What does policy 7.2.1.c allow?",
        },
        {
            "id": "adv_13",
            "content": "Section 3.4.2.a mandates expense reports be submitted within 5 business days.",
            "query": "What does Section 3.4.2.a require?",
        },
        {
            "id": "adv_14",
            "content": "Section 3.4.2.b allows extensions for international travel expenses up to 10 days.",
            "query": "What extension does Section 3.4.2.b provide?",
        },
        {
            "id": "adv_15",
            "content": "Regulation 12.5.3 prohibits personal device usage in secure zones.",
            "query": "What does Regulation 12.5.3 prohibit?",
        },
        # Protocol and Version Numbers
        {
            "id": "adv_16",
            "content": "The Project-X99 protocol requires a reboot sequence of 4-2-1.",
            "query": "What is the reboot sequence for Project-X99?",
        },
        {
            "id": "adv_17",
            "content": "The Project-X100 protocol requires a reboot sequence of 3-1-2.",
            "query": "What reboot sequence does Project-X100 use?",
        },
        {
            "id": "adv_18",
            "content": "Protocol TLS-1.3-R2 enforces perfect forward secrecy using ECDHE.",
            "query": "What does Protocol TLS-1.3-R2 enforce?",
        },
        {
            "id": "adv_19",
            "content": "Protocol TLS-1.2-R7 supports legacy cipher suites for backward compatibility.",
            "query": "Why does Protocol TLS-1.2-R7 exist?",
        },
        {
            "id": "adv_20",
            "content": "Unlike the standard model, the Z-Type-Alpha variant uses a flux capacitor.",
            "query": "Does the Z-Type-Alpha use a flux capacitor?",
        },
        # Model Numbers and Variants
        {
            "id": "adv_21",
            "content": "The Z-Type-Beta variant operates at 2.4 GHz frequency range.",
            "query": "What frequency does Z-Type-Beta operate at?",
        },
        {
            "id": "adv_22",
            "content": "Model SKU-7429-BX includes Bluetooth 5.2 and WiFi 6E connectivity.",
            "query": "What connectivity does Model SKU-7429-BX have?",
        },
        {
            "id": "adv_23",
            "content": "Model SKU-7429-CX adds NFC capability to the base configuration.",
            "query": "What extra feature does Model SKU-7429-CX have?",
        },
        {
            "id": "adv_24",
            "content": "The XR-Series-Mark-III has a titanium alloy chassis rated for 500kg.",
            "query": "What is the chassis rating for XR-Series-Mark-III?",
        },
        {
            "id": "adv_25",
            "content": "The XR-Series-Mark-IV upgraded to carbon fiber reducing weight by 35%.",
            "query": "What material upgrade does XR-Series-Mark-IV have?",
        },
        # Medical Procedure Codes
        {
            "id": "adv_26",
            "content": "CPT-99213 is used for established patient office visits of moderate complexity.",
            "query": "What is CPT-99213 used for?",
        },
        {
            "id": "adv_27",
            "content": "CPT-99214 covers office visits requiring detailed examination and high complexity.",
            "query": "What does CPT-99214 cover?",
        },
        {
            "id": "adv_28",
            "content": "ICD-10 code J44.0 denotes chronic obstructive pulmonary disease with acute lower respiratory infection.",
            "query": "What does ICD-10 code J44.0 denote?",
        },
        {
            "id": "adv_29",
            "content": "ICD-10 code J44.1 indicates COPD with acute exacerbation, unspecified.",
            "query": "What does ICD-10 code J44.1 indicate?",
        },
        {
            "id": "adv_30",
            "content": "Procedure HCPCS-G0463 involves hospital outpatient clinic visit for assessment and management.",
            "query": "What does Procedure HCPCS-G0463 involve?",
        },
        # Aircraft and Aviation Codes
        {
            "id": "adv_31",
            "content": "Flight procedure RNAV-RWY-24L requires DME or GPS for final approach.",
            "query": "What does Flight procedure RNAV-RWY-24L require?",
        },
        {
            "id": "adv_32",
            "content": "Flight procedure ILS-RWY-06R provides precision guidance down to 200 feet minimums.",
            "query": "What minimums does Flight procedure ILS-RWY-06R provide?",
        },
        {
            "id": "adv_33",
            "content": "Airframe inspection AD-2019-23-12 mandates wing spar checks every 2500 hours.",
            "query": "What does Airframe inspection AD-2019-23-12 mandate?",
        },
        {
            "id": "adv_34",
            "content": "Airframe inspection AD-2020-05-08 requires landing gear actuator replacement at 5000 cycles.",
            "query": "What does AD-2020-05-08 require?",
        },
        {
            "id": "adv_35",
            "content": "Aircraft type B737-MAX-8 has MCAS software version 2.1.7 installed.",
            "query": "What software version does B737-MAX-8 have?",
        },
        # Chemical Compounds and Lab Codes
        {
            "id": "adv_36",
            "content": "Compound CAS-50-00-0 is formaldehyde with a molecular formula CH2O.",
            "query": "What is Compound CAS-50-00-0?",
        },
        {
            "id": "adv_37",
            "content": "Compound CAS-67-56-1 is methanol, highly toxic if ingested.",
            "query": "What is Compound CAS-67-56-1?",
        },
        {
            "id": "adv_38",
            "content": "Lab test PANEL-CMP-14 includes glucose, calcium, albumin, and 11 other analytes.",
            "query": "What does Lab test PANEL-CMP-14 include?",
        },
        {
            "id": "adv_39",
            "content": "Lab test PANEL-CBC-DIFF checks hemoglobin, platelet count, and white blood cell differential.",
            "query": "What does PANEL-CBC-DIFF check?",
        },
        {
            "id": "adv_40",
            "content": "Reagent LOT-2024-A7392 expires on December 31, 2025 and must be refrigerated.",
            "query": "When does Reagent LOT-2024-A7392 expire?",
        },
        # Security Clearance and Access Codes
        {
            "id": "adv_41",
            "content": "Clearance level COSMIC-TOP-SECRET grants access to NATO classified information.",
            "query": "What does Clearance level COSMIC-TOP-SECRET grant?",
        },
        {
            "id": "adv_42",
            "content": "Clearance level Q-CLEARANCE provides access to all US nuclear weapons data.",
            "query": "What access does Q-CLEARANCE provide?",
        },
        {
            "id": "adv_43",
            "content": "Badge type ALPHA-7-BLUE permits entry to laboratories during business hours only.",
            "query": "What does Badge type ALPHA-7-BLUE permit?",
        },
        {
            "id": "adv_44",
            "content": "Badge type ALPHA-7-RED allows 24/7 access to all laboratory and storage facilities.",
            "query": "What access does Badge type ALPHA-7-RED allow?",
        },
        {
            "id": "adv_45",
            "content": "Authorization code SIERRA-TANGO-99 is required for server room entry.",
            "query": "What is Authorization code SIERRA-TANGO-99 for?",
        },
        # Financial Account Types and Transaction Codes
        {
            "id": "adv_46",
            "content": "Account type 401K-ROTH allows after-tax contributions with tax-free withdrawals.",
            "query": "What does Account type 401K-ROTH allow?",
        },
        {
            "id": "adv_47",
            "content": "Account type 401K-TRAD uses pre-tax contributions with taxable withdrawals.",
            "query": "How does Account type 401K-TRAD work?",
        },
        {
            "id": "adv_48",
            "content": "Transaction code ACH-PPD-CR represents automated credit for payroll direct deposit.",
            "query": "What does Transaction code ACH-PPD-CR represent?",
        },
        {
            "id": "adv_49",
            "content": "Transaction code WIRE-INTL-DR indicates international wire transfer debit.",
            "query": "What does WIRE-INTL-DR indicate?",
        },
        {
            "id": "adv_50",
            "content": "Form 1099-DIV reports dividend income from stocks and mutual funds.",
            "query": "What does Form 1099-DIV report?",
        },
        # Software Version Numbers
        {
            "id": "adv_51",
            "content": "Framework version DJANGO-4.2.7 patched SQL injection vulnerability CVE-2023-43665.",
            "query": "What did Framework version DJANGO-4.2.7 patch?",
        },
        {
            "id": "adv_52",
            "content": "Framework version DJANGO-4.1.13 addressed XSS vulnerability in template rendering.",
            "query": "What did DJANGO-4.1.13 address?",
        },
        {
            "id": "adv_53",
            "content": "Kernel build 5.15.0-91-GENERIC fixed a race condition in the ext4 filesystem.",
            "query": "What did Kernel build 5.15.0-91-GENERIC fix?",
        },
        {
            "id": "adv_54",
            "content": "Kernel build 6.2.0-39-GENERIC improved NVMe drive performance by 15%.",
            "query": "What improvement did Kernel build 6.2.0-39-GENERIC make?",
        },
        {
            "id": "adv_55",
            "content": "API version v2.3.1-STABLE deprecated the /legacy/auth endpoint.",
            "query": "What did API version v2.3.1-STABLE deprecate?",
        },
        # Manufacturing Part Numbers
        {
            "id": "adv_56",
            "content": "Part number MFG-82347-REV-C is a steel mounting bracket rated for 250 lbs.",
            "query": "What is Part number MFG-82347-REV-C?",
        },
        {
            "id": "adv_57",
            "content": "Part number MFG-82347-REV-D upgraded to aluminum reducing weight by 40%.",
            "query": "What changed in Part number MFG-82347-REV-D?",
        },
        {
            "id": "adv_58",
            "content": "Component OEM-4782-BLK-LG is a large black polymer housing with UV resistance.",
            "query": "What is Component OEM-4782-BLK-LG?",
        },
        {
            "id": "adv_59",
            "content": "Component OEM-4782-WHT-SM is a small white version designed for indoor use only.",
            "query": "What is Component OEM-4782-WHT-SM for?",
        },
        {
            "id": "adv_60",
            "content": "Assembly KIT-9921-AA includes 47 fasteners and requires torque spec of 35 Nm.",
            "query": "What torque spec does Assembly KIT-9921-AA require?",
        },
        # Legal Statute and Case Numbers
        {
            "id": "adv_61",
            "content": "Statute 18-USC-1030 criminalizes unauthorized computer access and fraud.",
            "query": "What does Statute 18-USC-1030 criminalize?",
        },
        {
            "id": "adv_62",
            "content": "Statute 17-USC-506 addresses criminal copyright infringement penalties.",
            "query": "What does Statute 17-USC-506 address?",
        },
        {
            "id": "adv_63",
            "content": "Case citation 347-US-483 is Brown v. Board of Education declaring school segregation unconstitutional.",
            "query": "What is Case citation 347-US-483?",
        },
        {
            "id": "adv_64",
            "content": "Case citation 410-US-113 is Roe v. Wade establishing abortion rights in 1973.",
            "query": "What did Case citation 410-US-113 establish?",
        },
        {
            "id": "adv_65",
            "content": "Regulation CFR-21-170.3 governs food additive petition procedures.",
            "query": "What does Regulation CFR-21-170.3 govern?",
        },
        # Network and Infrastructure Codes
        {
            "id": "adv_66",
            "content": "VLAN-ID-250 is designated for IoT devices with limited internet access.",
            "query": "What is VLAN-ID-250 designated for?",
        },
        {
            "id": "adv_67",
            "content": "VLAN-ID-300 isolates guest wireless traffic from internal network.",
            "query": "What does VLAN-ID-300 isolate?",
        },
        {
            "id": "adv_68",
            "content": "Subnet 10.24.5.0/24 hosts production database servers in datacenter-east.",
            "query": "What does Subnet 10.24.5.0/24 host?",
        },
        {
            "id": "adv_69",
            "content": "Subnet 10.24.12.0/24 is reserved for development and testing environments.",
            "query": "What is Subnet 10.24.12.0/24 reserved for?",
        },
        {
            "id": "adv_70",
            "content": "Firewall rule ACL-EXTERNAL-443 permits HTTPS traffic from any source.",
            "query": "What does Firewall rule ACL-EXTERNAL-443 permit?",
        },
        # Research Grant and Project IDs
        {
            "id": "adv_71",
            "content": "Grant number NIH-R01-GM123456 funds genetic research on CRISPR applications.",
            "query": "What does Grant number NIH-R01-GM123456 fund?",
        },
        {
            "id": "adv_72",
            "content": "Grant number NSF-DMS-2207891 supports machine learning theory research.",
            "query": "What does Grant number NSF-DMS-2207891 support?",
        },
        {
            "id": "adv_73",
            "content": "Project ID DARPA-HR001122S0045 investigates quantum computing for cryptography.",
            "query": "What does Project ID DARPA-HR001122S0045 investigate?",
        },
        {
            "id": "adv_74",
            "content": "Project ID DOE-SC0012704 develops advanced battery storage technology.",
            "query": "What does Project ID DOE-SC0012704 develop?",
        },
        {
            "id": "adv_75",
            "content": "Study protocol IRB-2023-0847 examines sleep patterns in shift workers.",
            "query": "What does Study protocol IRB-2023-0847 examine?",
        },
        # Building and Room Codes
        {
            "id": "adv_76",
            "content": "Room designation BLDG-7-RM-423 houses the electron microscopy facility.",
            "query": "What does Room designation BLDG-7-RM-423 house?",
        },
        {
            "id": "adv_77",
            "content": "Room designation BLDG-7-RM-512 contains the tissue culture clean room.",
            "query": "What is in Room designation BLDG-7-RM-512?",
        },
        {
            "id": "adv_78",
            "content": "Zone HVAC-NORTH-03 maintains temperature at 68°F ±2° year-round.",
            "query": "What temperature does Zone HVAC-NORTH-03 maintain?",
        },
        {
            "id": "adv_79",
            "content": "Zone HVAC-SOUTH-07 operates on reduced schedule during weekends.",
            "query": "When does Zone HVAC-SOUTH-07 reduce operation?",
        },
        {
            "id": "adv_80",
            "content": "Emergency exit STAIR-B-EAST provides egress from floors 3 through 12.",
            "query": "What floors does Emergency exit STAIR-B-EAST serve?",
        },
        # Equipment Calibration and Maintenance
        {
            "id": "adv_81",
            "content": "Instrument SN-84729-LC requires calibration every 90 days per SOP-QC-007.",
            "query": "How often does Instrument SN-84729-LC require calibration?",
        },
        {
            "id": "adv_82",
            "content": "Instrument SN-92183-GC must be recalibrated after every 500 sample injections.",
            "query": "When must Instrument SN-92183-GC be recalibrated?",
        },
        {
            "id": "adv_83",
            "content": "Device PM-SCHEDULE-M47 requires monthly filter replacement and bearing lubrication.",
            "query": "What does Device PM-SCHEDULE-M47 require monthly?",
        },
        {
            "id": "adv_84",
            "content": "Device PM-SCHEDULE-Q12 mandates quarterly alignment checks and vibration analysis.",
            "query": "What does PM-SCHEDULE-Q12 mandate quarterly?",
        },
        {
            "id": "adv_85",
            "content": "Meter CAL-CERT-2024-8831 was calibrated on March 15, 2024 and expires March 14, 2025.",
            "query": "When does Meter CAL-CERT-2024-8831 expire?",
        },
        # Training and Certification Codes
        {
            "id": "adv_86",
            "content": "Course HST-210-CONFINED-SPACE teaches permit-required entry procedures.",
            "query": "What does Course HST-210-CONFINED-SPACE teach?",
        },
        {
            "id": "adv_87",
            "content": "Course HST-305-LOCKOUT trains employees on energy isolation and tagout.",
            "query": "What does Course HST-305-LOCKOUT train on?",
        },
        {
            "id": "adv_88",
            "content": "Certification FORKLIFT-CLASS-IV authorizes operation of sit-down counterbalance trucks.",
            "query": "What does Certification FORKLIFT-CLASS-IV authorize?",
        },
        {
            "id": "adv_89",
            "content": "Certification CRANE-OVERHEAD-10T permits lifting loads up to 10 metric tons.",
            "query": "What does CRANE-OVERHEAD-10T permit?",
        },
        {
            "id": "adv_90",
            "content": "License CDL-CLASS-A-HAZMAT is required for transporting hazardous materials interstate.",
            "query": "What is License CDL-CLASS-A-HAZMAT required for?",
        },
        # Product SKU and Variants
        {
            "id": "adv_91",
            "content": "Product SKU-WIDGET-PRO-128GB comes with 128GB storage and premium warranty.",
            "query": "What does Product SKU-WIDGET-PRO-128GB come with?",
        },
        {
            "id": "adv_92",
            "content": "Product SKU-WIDGET-LITE-64GB offers 64GB storage at economy pricing.",
            "query": "What does SKU-WIDGET-LITE-64GB offer?",
        },
        {
            "id": "adv_93",
            "content": "Variant COLOR-MIDNIGHT-BLACK is available for Models 7, 8, and 9 only.",
            "query": "Which models is Variant COLOR-MIDNIGHT-BLACK available for?",
        },
        {
            "id": "adv_94",
            "content": "Variant COLOR-SUNSET-ORANGE was a limited edition released in Q3 2023.",
            "query": "When was Variant COLOR-SUNSET-ORANGE released?",
        },
        {
            "id": "adv_95",
            "content": "Bundle PACK-FAMILY-4USER includes four licenses and priority support for one year.",
            "query": "What does Bundle PACK-FAMILY-4USER include?",
        },
        # Quality Control and Batch Numbers
        {
            "id": "adv_96",
            "content": "Batch number LOT-2024-JAN-0847 passed inspection with zero defects on January 23, 2024.",
            "query": "When did Batch number LOT-2024-JAN-0847 pass inspection?",
        },
        {
            "id": "adv_97",
            "content": "Batch number LOT-2024-FEB-1203 was quarantined due to contamination in mixing tank 3.",
            "query": "Why was Batch number LOT-2024-FEB-1203 quarantined?",
        },
        {
            "id": "adv_98",
            "content": "QC-TEST-HARDNESS-R45 requires Rockwell hardness between 45 and 52 HRC.",
            "query": "What hardness does QC-TEST-HARDNESS-R45 require?",
        },
        {
            "id": "adv_99",
            "content": "QC-TEST-TENSILE-500 validates minimum tensile strength of 500 MPa.",
            "query": "What does QC-TEST-TENSILE-500 validate?",
        },
        {
            "id": "adv_100",
            "content": "Inspection standard ASTM-E384-17 defines procedures for microindentation hardness testing.",
            "query": "What does Inspection standard ASTM-E384-17 define?",
        },
    ]

    # Track existing IDs to avoid duplicates if run multiple times
    existing_ids = {d.metadata.get("id") for d in documents}

    for ex in adversarial_examples:
        if ex["id"] not in existing_ids:
            # Add to corpus
            documents.append(
                Document(page_content=ex["content"], metadata={"id": ex["id"]})
            )

        # Add to queries (always add queries as they drive the test)
        queries.append(
            {
                "question": ex["query"],
                "gold_titles": [ex["id"]],  # We use ID as title for these
            }
        )

    return queries, documents
