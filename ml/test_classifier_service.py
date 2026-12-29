
from app.services.classifier import classifier


test_tickets = [
    "The air conditioner in room 204 is not working.",
    "Please send two extra towels to room 105.",
    "The hotel Wi-Fi is not connecting.",
    "The guest needs assistance with their luggage.",
    "A duplicate charge appeared on the guest's bill.",
    "The guest's reservation cannot be found.",
]


for ticket in test_tickets:
    result = classifier.predict(ticket)

    print("\nTicket:", ticket)
    print("Category:", result["category"])
    print("Department:", result["department"])
    print("Confidence:", result["confidence"])
    print("Manual review:", result["requires_manual_review"])
