"""
agent.py — MediCare General Hospital Patient Assistant
Shared agent module — importable by both the notebook and Streamlit app.
"""

import os
import datetime
from dotenv import load_dotenv
from typing import TypedDict, List

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── Documents ──────────────────────────────────────────────────────────────────

DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "OPD Timings and Department Schedule",
        "text": """MediCare General Hospital operates Outpatient Department (OPD) services six days a week,
Monday through Saturday. General OPD runs from 8:00 AM to 2:00 PM every weekday and from
8:00 AM to 12:00 PM on Saturdays. OPD is closed on Sundays and public holidays.

Department-specific OPD schedules:
- Cardiology: Monday, Wednesday, Friday — 9:00 AM to 12:00 PM
- Neurology: Tuesday, Thursday — 10:00 AM to 1:00 PM
- Orthopedics: Monday to Friday — 9:00 AM to 12:30 PM
- Pediatrics: Monday to Saturday — 8:30 AM to 1:00 PM
- Gynecology & Obstetrics: Monday to Friday — 9:00 AM to 1:00 PM
- Dermatology: Tuesday, Thursday, Saturday — 10:00 AM to 12:00 PM
- Ophthalmology: Monday, Wednesday, Friday — 9:00 AM to 12:00 PM
- ENT: Tuesday, Thursday, Saturday — 9:30 AM to 12:30 PM
- Gastroenterology: Monday, Wednesday — 10:00 AM to 1:00 PM
- Urology: Tuesday, Friday — 10:00 AM to 12:30 PM
- Psychiatry: Monday to Friday — 11:00 AM to 1:00 PM
- Endocrinology: Wednesday, Friday — 10:00 AM to 12:00 PM

Patients are advised to arrive at least 15 minutes before their scheduled OPD time.
Tokens are issued on a first-come, first-served basis. Online appointment booking is also
available to avoid waiting. For updated OPD schedules, call 040-12345678.""",
    },
    {
        "id": "doc_002",
        "topic": "Doctor Directory and Specializations",
        "text": """MediCare General Hospital has a team of experienced consultants across all major specialties.

Key Consultants:
- Dr. Ramesh Iyer (MD, DM) — Senior Cardiologist. Expertise: Interventional Cardiology,
  Echocardiography, Heart Failure Management. OPD: Mon, Wed, Fri.
- Dr. Sunita Rao (MD, DM) — Neurologist. Expertise: Epilepsy, Stroke, Parkinson's Disease,
  Multiple Sclerosis. OPD: Tue, Thu.
- Dr. Anil Mehta (MS, DNB) — Orthopedic Surgeon. Expertise: Joint Replacement, Spine Surgery,
  Sports Injuries, Fracture Management. OPD: Mon–Fri.
- Dr. Priya Sharma (MD, DCH) — Senior Pediatrician. Expertise: Newborn Care, Vaccination,
  Child Nutrition, Developmental Disorders. OPD: Mon–Sat.
- Dr. Kavitha Nair (MD, DGO) — Gynecologist & Obstetrician. Expertise: High-Risk Pregnancy,
  Laparoscopic Surgery, Infertility Management. OPD: Mon–Fri.
- Dr. Vikram Singh (MD) — Dermatologist. Expertise: Acne, Psoriasis, Skin Allergy,
  Cosmetic Dermatology. OPD: Tue, Thu, Sat.
- Dr. Deepa Krishnan (MS, DO) — Ophthalmologist. Expertise: Cataract, Glaucoma,
  LASIK, Retinal Diseases. OPD: Mon, Wed, Fri.
- Dr. Mohan Gupta (MS) — ENT Specialist. Expertise: Sinusitis, Hearing Loss,
  Tonsillectomy, Voice Disorders. OPD: Tue, Thu, Sat.
- Dr. Suresh Patel (DM) — Gastroenterologist. Expertise: Liver Disease, IBD, Endoscopy. OPD: Mon, Wed.
- Dr. Lalitha Bose (MD) — Endocrinologist. Expertise: Diabetes, Thyroid Disorders, Hormonal Issues. OPD: Wed, Fri.

All doctors are available by prior appointment. Walk-in consultations are subject to token availability.""",
    },
    {
        "id": "doc_003",
        "topic": "Consultation Fees and Payment Methods",
        "text": """MediCare General Hospital follows a transparent fee structure for all consultations and services.

Consultation Fees:
- General OPD (First Visit): Rs. 300 per consultation
- General OPD (Follow-up within 7 days): Rs. 150 per consultation
- Senior Consultant / Specialist OPD: Rs. 500–Rs. 700 per consultation
- Super Specialist (Cardiology, Neurology, Gastroenterology): Rs. 800–Rs. 1,000 per consultation
- Emergency Consultation: Rs. 500 (added to emergency charges)
- Telemedicine / Video Consultation: Rs. 400 per session

Additional Procedure Fees:
- Minor Procedures (dressing, injections): Rs. 100–Rs. 500
- ECG: Rs. 200
- X-Ray (per plate): Rs. 250–Rs. 400
- Ultrasound: Rs. 500–Rs. 800
- MRI: Rs. 3,500–Rs. 6,000 (depending on body part)
- CT Scan: Rs. 2,500–Rs. 5,000

Payment Methods Accepted:
- Cash at the billing counter
- Debit Card and Credit Card (Visa, Mastercard, RuPay)
- UPI payments (Google Pay, PhonePe, Paytm, BHIM)
- Net Banking
- Cashless insurance (subject to empanelment — see Insurance document)

All payments are processed at the hospital billing counter located near the main entrance on Ground Floor.
Receipts are issued for every payment. EMI options are available for bills above Rs. 10,000 through
select banks. For billing queries, call 040-12345679.""",
    },
    {
        "id": "doc_004",
        "topic": "Appointment Booking Process",
        "text": """MediCare General Hospital offers three convenient ways to book an appointment with a doctor.

1. Online Booking (Recommended):
   - Visit the hospital website: www.medicarehospital.in
   - Click on "Book Appointment" on the homepage
   - Select your department and preferred doctor
   - Choose a date and available time slot
   - Enter your name, mobile number, and reason for visit
   - Confirm the booking — you will receive an SMS and email confirmation
   - Online appointments are available 24 hours in advance

2. Phone Booking:
   - Call the appointment helpline: 040-12345678 (Available 8:00 AM to 8:00 PM, Mon–Sat)
   - Speak to a patient coordinator to schedule your appointment
   - You will receive an SMS confirmation with appointment details

3. Walk-in Registration:
   - Visit the hospital registration counter (Ground Floor, Counter 1–5)
   - Timings: 7:30 AM to 1:30 PM (Monday–Saturday)
   - Carry a valid ID proof (Aadhaar, Passport, Driving License)
   - For follow-up appointments, carry your previous prescription/MR Number
   - Tokens are issued on first-come, first-served basis

Cancellation and Rescheduling:
   - Cancel or reschedule at least 2 hours before your appointment
   - Call 040-12345678 or use the website to cancel
   - No cancellation fee for first-time cancellations

Important: For emergencies, do NOT book an appointment — proceed directly to the Emergency Department.""",
    },
    {
        "id": "doc_005",
        "topic": "Insurance and Cashless Treatment",
        "text": """MediCare General Hospital is empanelled with over 20 insurance companies and Third-Party
Administrators (TPAs) to offer cashless treatment to policyholders.

Empanelled Insurance Providers (Cashless Treatment Available):
1. Star Health and Allied Insurance
2. New India Assurance
3. United India Insurance
4. Oriental Insurance
5. National Insurance Company
6. HDFC ERGO Health Insurance
7. ICICI Lombard General Insurance
8. Bajaj Allianz General Insurance
9. Reliance General Insurance
10. Niva Bupa Health Insurance (formerly Max Bupa)
11. Care Health Insurance (formerly Religare)
12. Aditya Birla Health Insurance
13. SBI General Insurance
14. Tata AIG General Insurance
15. Cholamandalam MS General Insurance

Process for Cashless Treatment:
- Carry your insurance card and a valid photo ID
- Visit the Insurance Desk (Ground Floor, near Main Entrance) upon arrival
- Submit the pre-authorization request form
- The hospital insurance team will coordinate with the TPA for approval
- Typical approval time: 30–60 minutes for planned procedures
- Emergency cases are given immediate treatment; authorization is processed simultaneously

Reimbursement Claims:
- If your insurer is not empanelled, you can pay and claim reimbursement
- Collect original bills, discharge summary, investigation reports, and prescriptions
- Submit to your insurance company within 30 days of discharge

For insurance queries: 040-12345680 or insurance@medicarehospital.in""",
    },
    {
        "id": "doc_006",
        "topic": "Emergency Services and Ambulance",
        "text": """MediCare General Hospital provides 24/7 emergency medical services with a fully equipped
Emergency Department (ED) staffed by trained emergency physicians and nurses round the clock.

Emergency Services Available:
- Cardiac emergencies (heart attack, arrhythmia)
- Stroke and neurological emergencies
- Trauma care (accident, fracture, head injury)
- Respiratory distress (asthma, COPD exacerbation)
- Pediatric emergencies
- Poisoning and overdose management
- Obstetric emergencies
- Burns and wound management
- Diabetic emergencies (hypoglycemia, DKA)

Emergency Helpline (24/7): 040-99887766
Ambulance Service (24/7): 040-99887755

Ambulance Fleet:
- Basic Life Support (BLS) Ambulances: Equipped with first aid, oxygen, stretcher
- Advanced Life Support (ALS) Ambulances: Equipped with defibrillator, cardiac monitor, IV medications
- Neonatal Ambulance: For newborn transport

Emergency Department Location: Ground Floor, Main Building — accessible directly from the main gate.
The ED has a dedicated entrance separate from the main OPD entrance.

Triage Process:
Patients are triaged by priority: Critical (Red) → Urgent (Yellow) → Non-urgent (Green).
Critical patients are attended to immediately. Please do not bring walk-in OPD cases to Emergency.

For life-threatening emergencies, call 040-99887766 immediately. Average ambulance response
time within the city: 12–15 minutes.""",
    },
    {
        "id": "doc_007",
        "topic": "Pharmacy and Laboratory Services",
        "text": """MediCare General Hospital provides in-house pharmacy and diagnostic laboratory services
for the convenience of patients.

Hospital Pharmacy:
- Location: Ground Floor, adjacent to the OPD registration counter
- Timings: 8:00 AM to 9:00 PM (Monday–Saturday); 9:00 AM to 2:00 PM (Sunday)
- 24-hour pharmacy available near the Emergency Department for urgent medication needs
- All branded and generic medicines are available at regulated MRP prices
- Medicines prescribed by hospital doctors are given priority
- Cold chain medicines (insulin, vaccines) are stored under proper conditions

Laboratory (Pathology & Biochemistry):
- Location: Ground Floor, East Wing
- Timings: 7:00 AM to 7:00 PM (Monday–Saturday); 7:00 AM to 12:00 PM (Sunday)
- Services: Complete Blood Count (CBC), Liver Function Test (LFT), Kidney Function Test (KFT),
  Lipid Profile, Thyroid Panel, HbA1c, Blood Sugar (Fasting/PP), Urine Analysis,
  Stool Examination, Blood Cultures, Hormonal Assays, COVID-19 RT-PCR, Dengue NS1, Malaria Antigen
- Sample Collection at Home: Available 7:00 AM to 10:00 AM. Call 040-12345681 to book home collection
- Reports: Most routine reports within 4–6 hours. Special/culture reports in 24–72 hours
- Reports are also available online via the patient portal at www.medicarehospital.in/reports

Radiology:
- X-Ray, Ultrasound, CT Scan, MRI, and Mammography available on the First Floor
- Timings: 8:00 AM to 8:00 PM (Mon–Sat); 9:00 AM to 2:00 PM (Sunday)""",
    },
    {
        "id": "doc_008",
        "topic": "Ward Types and Room Charges",
        "text": """MediCare General Hospital offers a range of inpatient accommodation options to suit
different needs and budgets.

Ward and Room Options:

1. General Ward:
   - Multi-bed wards (8–12 beds per ward)
   - Charge: Rs. 800 per day
   - Includes: Nursing care, meals (2 meals/day), basic amenities

2. Semi-Private Ward:
   - 2–4 beds per room with curtain partitions
   - Charge: Rs. 1,500 per day
   - Includes: Nursing care, meals (3 meals/day), TV, individual locker

3. Private Room:
   - Single-occupancy room with attached bathroom
   - Charge: Rs. 3,000 per day
   - Includes: 24-hour nursing, 3 meals/day, TV, AC, wi-fi (password at reception), sofa for attendant

4. Deluxe Private Room:
   - Spacious single room with premium furnishings
   - Charge: Rs. 4,500 per day
   - Includes: All private room amenities + mini-fridge, extra bed for attendant, premium meals

5. Suite:
   - Luxury suite with separate living area
   - Charge: Rs. 7,000 per day
   - Includes: All deluxe amenities + separate attendant room, butler service, premium channel TV

ICU and Specialty Units:
- Medical ICU (MICU): Rs. 8,000–Rs. 12,000 per day
- Surgical ICU (SICU): Rs. 10,000–Rs. 14,000 per day
- Neonatal ICU (NICU): Rs. 6,000–Rs. 10,000 per day
- Cardiac Care Unit (CCU): Rs. 9,000–Rs. 13,000 per day

Note: Room charges are exclusive of doctor fees, investigations, and medication costs.
For room availability and advance booking, call 040-12345682.""",
    },
    {
        "id": "doc_009",
        "topic": "Health Packages and Preventive Checkups",
        "text": """MediCare General Hospital offers comprehensive preventive health checkup packages
designed for different age groups and health needs.

Available Health Packages:

1. Basic Health Checkup (Rs. 1,499):
   - CBC, Blood Sugar (F), Lipid Profile, LFT, KFT, Urine Analysis, X-Ray Chest, ECG
   - Suitable for: Adults (18–40 years)

2. Executive Health Checkup (Rs. 2,999):
   - All Basic tests + Thyroid Panel (TSH, T3, T4), HbA1c, Vitamin D, Vitamin B12, PSA (men)
   - Consultation with General Physician included
   - Suitable for: Adults (40–60 years) or working professionals

3. Senior Citizen Health Package (Rs. 3,999):
   - All Executive tests + Bone Density (DEXA Scan), Eye Checkup (Ophthalmology), Audiometry,
     Spirometry (Lung Function), ECG + 2D Echo, Calcium, Uric Acid, Stool Examination
   - Consultation with Senior Physician + report discussion
   - Suitable for: Adults above 60 years

4. Women's Health Package (Rs. 2,799):
   - CBC, Thyroid, Blood Sugar, LFT, KFT, Pap Smear, Mammogram, Pelvic Ultrasound,
     Vitamin D, Vitamin B12, Iron Studies, Gynecology consultation
   - Suitable for: Women (25–60 years)

5. Cardiac Screening Package (Rs. 3,499):
   - Lipid Profile, Blood Sugar, ECG, 2D Echo, Treadmill Test (TMT), Cardiology Consultation
   - Suitable for: Individuals with family history of heart disease or symptoms

6. Diabetes Care Package (Rs. 1,999):
   - HbA1c, Fasting and PP Blood Sugar, Kidney Profile, Urine Microalbumin, Eye Checkup,
     Foot Examination, Endocrinology Consultation

All packages include a comprehensive report summary and doctor consultation.
To book a health package, call 040-12345683 or visit www.medicarehospital.in/health-packages.""",
    },
    {
        "id": "doc_010",
        "topic": "Patient Support, Helpline Numbers, and When Agent Cannot Help",
        "text": """MediCare General Hospital is committed to providing excellent patient support at every step.

Key Helpline Numbers:
- Main Helpline (General Enquiries & Appointments): 040-12345678
  Available: Monday–Saturday, 8:00 AM to 8:00 PM
- Emergency (24/7): 040-99887766
- Ambulance (24/7): 040-99887755
- Billing Enquiries: 040-12345679
- Insurance Desk: 040-12345680
- Laboratory / Home Sample Collection: 040-12345681
- Ward & Room Booking: 040-12345682
- Health Packages: 040-12345683
- Feedback & Complaints: 040-12345684

Hospital Address: MediCare General Hospital, Survey No. 47, Jubilee Hills,
Hyderabad — 500033, Telangana, India.

Email: info@medicarehospital.in | Website: www.medicarehospital.in

Patient Rights:
- Every patient has the right to information about their diagnosis and treatment
- You may request a second opinion at any time
- Patient records can be obtained from the Medical Records Department (Ground Floor)

Feedback & Grievances:
- Drop a feedback form at any nursing station or reception counter
- Email: feedback@medicarehospital.in | Helpline: 040-12345684
- Grievances are addressed within 48 working hours

If the AI Assistant Cannot Help:
If this assistant does not have the answer to your question — for example, questions about
specific doctor personal schedules, real-time bed availability, specific bill amounts, or
personalised medical advice — please call our main helpline at 040-12345678. Our patient
coordinators are happy to assist you. For medical emergencies, always call 040-99887766.""",
    },
]

# ── State ──────────────────────────────────────────────────────────────────────

class CapstoneState(TypedDict):
    question:      str
    messages:      List[dict]
    route:         str
    retrieved:     str
    sources:       List[str]
    tool_result:   str
    answer:        str
    faithfulness:  float
    eval_retries:  int
    user_name:     str   # domain-specific: remember patient's name


# ── Constants ──────────────────────────────────────────────────────────────────

FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES       = 2


def build_agent():
    """Build and return (app, embedder, collection). Call once and cache."""

    llm      = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # ── ChromaDB ───────────────────────────────────────────────────────────────
    client = chromadb.Client()
    try:
        client.delete_collection("capstone_kb")
    except Exception:
        pass
    collection = client.create_collection("capstone_kb")

    texts      = [d["text"]  for d in DOCUMENTS]
    ids        = [d["id"]    for d in DOCUMENTS]
    embeddings = embedder.encode(texts).tolist()

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
    )

    # ── Node functions ─────────────────────────────────────────────────────────

    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        # Extract patient name if mentioned
        user_name = state.get("user_name", "")
        q_lower = state["question"].lower()
        if "my name is" in q_lower:
            parts = q_lower.split("my name is")
            if len(parts) > 1:
                name_raw = parts[1].strip().split()[0].capitalize()
                user_name = name_raw
        return {"messages": msgs, "user_name": user_name}

    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent   = "; ".join(
            f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]
        ) or "none"

        prompt = f"""You are a router for a chatbot about MediCare General Hospital.

Available options:
- retrieve: search the knowledge base for hospital information (OPD timings, doctors, fees, insurance, appointments, wards, pharmacy, health packages)
- memory_only: answer from conversation history only (e.g. 'what did you just say?', 'repeat that', 'what did you tell me about...')
- tool: use the datetime tool (use when patient asks about today's date, what day it is today, or whether OPD is open today)

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""

        response = llm.invoke(prompt)
        decision = response.content.strip().lower()

        if "memory" in decision:
            decision = "memory_only"
        elif "tool" in decision:
            decision = "tool"
        else:
            decision = "retrieve"

        return {"route": decision}

    def retrieval_node(state: CapstoneState) -> dict:
        q_emb   = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks  = results["documents"][0]
        topics  = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(
            f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks))
        )
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    def tool_node(state: CapstoneState) -> dict:
        now      = datetime.datetime.now()
        day_name = now.strftime("%A")
        date_str = now.strftime("%B %d, %Y")
        tool_result = (
            f"Today is {day_name}, {date_str}. "
            f"The current time is {now.strftime('%I:%M %p')}."
        )
        return {"tool_result": tool_result}

    def answer_node(state: CapstoneState) -> dict:
        question     = state["question"]
        retrieved    = state.get("retrieved", "")
        tool_result  = state.get("tool_result", "")
        messages     = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        user_name    = state.get("user_name", "")

        context_parts = []
        if retrieved:
            context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:
            context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)

        name_intro = f" You are speaking with {user_name}." if user_name else ""

        if context:
            system_content = (
                f"You are a helpful, empathetic patient assistant for MediCare General Hospital.{name_intro}\n"
                "Answer using ONLY the information provided in the context below.\n"
                "If the answer is not in the context, say: "
                "'I don't have that information. Please call our helpline at 040-12345678 for accurate assistance.'\n"
                "Do NOT add information from your training data.\n"
                "Be concise, warm, and professional. If a patient asks about an emergency, "
                "always give the emergency helpline 040-99887766 immediately.\n\n"
                f"{context}"
            )
        else:
            system_content = (
                f"You are a helpful, empathetic patient assistant for MediCare General Hospital.{name_intro}\n"
                "Answer based on the conversation history.\n"
                "If you don't know something, say: "
                "'I don't have that information. Please call our helpline at 040-12345678 for accurate assistance.'"
            )

        if eval_retries > 0:
            system_content += (
                "\n\nIMPORTANT: Your previous answer did not meet quality standards. "
                "Answer using ONLY information explicitly stated in the context above."
            )

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            lc_msgs.append(
                HumanMessage(content=msg["content"])
                if msg["role"] == "user"
                else AIMessage(content=msg["content"])
            )
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    def eval_node(state: CapstoneState) -> dict:
        answer  = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)

        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}

        prompt = (
            "Rate faithfulness: does this answer use ONLY information from the context?\n"
            "Reply with ONLY a number between 0.0 and 1.0.\n"
            "1.0 = fully faithful. 0.5 = some hallucination. 0.0 = mostly hallucinated.\n\n"
            f"Context: {context}\nAnswer: {answer[:300]}"
        )
        result = llm.invoke(prompt).content.strip()
        try:
            score = float(result.split()[0].replace(",", "."))
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 0.5

        gate = "✅" if score >= FAITHFULNESS_THRESHOLD else "⚠️"
        print(f"  [eval] Faithfulness: {score:.2f} {gate}")
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    # ── Routing functions ──────────────────────────────────────────────────────

    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool":        return "tool"
        if route == "memory_only": return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score   = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # ── Graph assembly ─────────────────────────────────────────────────────────
    graph = StateGraph(CapstoneState)

    graph.add_node("memory",   memory_node)
    graph.add_node("router",   router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip",     skip_retrieval_node)
    graph.add_node("tool",     tool_node)
    graph.add_node("answer",   answer_node)
    graph.add_node("eval",     eval_node)
    graph.add_node("save",     save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")

    graph.add_conditional_edges(
        "router", route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"},
    )

    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip",     "answer")
    graph.add_edge("tool",     "answer")
    graph.add_edge("answer",   "eval")

    graph.add_conditional_edges(
        "eval", eval_decision,
        {"answer": "answer", "save": "save"},
    )
    graph.add_edge("save", END)

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)

    return app, embedder, collection
