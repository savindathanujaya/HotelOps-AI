
from pathlib import Path
import joblib

MODEL_PATH = Path("models/hotel_ticket_classifier.joblib")

DEPARTMENT_MAP = {
    "Maintenance": "Engineering",
    "Housekeeping": "Housekeeping",
    "IT Support": "IT",
    "Guest Services": "Guest Services",
    "Billing": "Finance",
    "Reservations": "Reservations",
}

model = joblib.load(MODEL_PATH)

test_tickets = [
    "The air conditioner in room 204 is not cooling.",
    "The guest needs two additional towels.",
    "The hotel Wi-Fi is not working.",
    "The customer says they were charged twice.",
    "The guest cannot find their reservation.",
    "Please arrange assistance with guest luggage.",
]

print("=" * 60)
print("HOTEL OPS AI - NEW TICKET PREDICTIONS")
print("=" * 60)

for ticket in test_tickets:
    probabilities = model.predict_proba([ticket])[0]
    best_index = probabilities.argmax()

    category = model.classes_[best_index]
    confidence = probabilities[best_index]
    department = DEPARTMENT_MAP[category]

    print("\nTicket:", ticket)
    print("Predicted category:", category)
    print("Assigned department:", department)
    print(f"Confidence: {confidence:.2%}")

    if confidence < 0.60:
        print("Action: Manual review recommended")
    else:
        print("Action: Prediction available for staff review")
