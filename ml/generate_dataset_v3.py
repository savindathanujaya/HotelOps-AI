
import random
from pathlib import Path

import pandas as pd

random.seed(42)

OUTPUT_PATH = Path("data/synthetic_tickets_v3.csv")

locations = [
    "room 101", "room 204", "room 305", "room 412",
    "the lobby", "the restaurant", "the reception area",
    "the second floor", "the conference area", "the hotel"
]

templates = {
    "Maintenance": [
        "The air conditioner in {place} is not working.",
        "There is a water leak in {place}.",
        "The light in {place} is broken.",
        "The shower in {place} has no hot water.",
        "The door lock in {place} is not functioning.",
        "The television in {place} will not turn on.",
        "The room heater in {place} is not producing heat.",
        "A plumbing problem has been reported in {place}.",
        "The refrigerator in {place} is not cooling.",
        "The electrical socket in {place} is damaged.",
        "The air conditioning in {place} is making a loud noise.",
        "The toilet in {place} is blocked.",
        "A maintenance inspection is required in {place}.",
        "The ceiling fan in {place} is not rotating.",
        "The water pressure in {place} is very low.",
        "The window handle in {place} is damaged.",
        "The lighting system in {place} has stopped working.",
        "A furniture item in {place} is broken.",
        "The hot water supply in {place} is unavailable.",
        "The drainage system in {place} is not working."
    ],

    "Housekeeping": [
        "The guest needs extra towels in {place}.",
        "The room in {place} needs cleaning.",
        "Fresh bedsheets are required in {place}.",
        "The bathroom in {place} has not been cleaned.",
        "Please arrange room cleaning in {place}.",
        "Additional pillows are needed in {place}.",
        "Clean blankets are required in {place}.",
        "Used towels need replacing in {place}.",
        "The floor in {place} is dirty.",
        "Toiletries need to be provided in {place}.",
        "Fresh bed linen is required in {place}.",
        "The waste bin in {place} needs emptying.",
        "A housekeeping inspection is needed in {place}.",
        "An additional blanket is requested in {place}.",
        "The bathroom in {place} needs attention.",
        "The scheduled cleaning in {place} was missed.",
        "More soap and shampoo are needed in {place}.",
        "Dirty towels need replacing in {place}.",
        "The room in {place} needs a fresh setup.",
        "A housekeeping refresh is requested in {place}."
    ],

    "IT Support": [
        "The Wi-Fi connection in {place} is not working.",
        "The guest cannot connect to the network in {place}.",
        "The computer in {place} is not responding.",
        "The hotel booking system in {place} is unavailable.",
        "The printer in {place} is not printing.",
        "A staff member cannot log in from {place}.",
        "The payment terminal in {place} has lost connection.",
        "The network in {place} keeps disconnecting.",
        "Internet access is unavailable in {place}.",
        "The hotel software in {place} displays an error.",
        "The front desk computer in {place} has frozen.",
        "A staff password needs resetting in {place}.",
        "The wireless network in {place} is very slow.",
        "The card reader in {place} is not connecting.",
        "The email system in {place} is unavailable.",
        "A staff account used in {place} is locked.",
        "The network printer in {place} is offline.",
        "The hotel application in {place} keeps crashing.",
        "The internet connection in {place} is down.",
        "The computer system in {place} needs technical support."
    ],

    "Guest Services": [
        "The guest needs luggage assistance in {place}.",
        "Please arrange a taxi for a guest in {place}.",
        "A guest needs directions from {place}.",
        "Airport transport is requested from {place}.",
        "A guest needs information about hotel facilities in {place}.",
        "Please assist with a special guest request in {place}.",
        "A guest needs help contacting the concierge in {place}.",
        "Sightseeing information is requested in {place}.",
        "A wake-up call is requested for a guest in {place}.",
        "A guest needs help carrying bags in {place}.",
        "A visitor needs check-out information in {place}.",
        "Transportation assistance is requested in {place}.",
        "A guest has a general enquiry at {place}.",
        "A guest needs directions to the restaurant from {place}.",
        "Accessibility assistance is requested in {place}.",
        "A guest needs information about nearby services in {place}.",
        "A guest has a lost property enquiry at {place}.",
        "A tour arrangement is requested from {place}.",
        "A guest needs general assistance in {place}.",
        "Porter assistance is requested in {place}."
    ],

    "Billing": [
        "The guest says they were charged twice in {place}.",
        "An incorrect amount appears on a bill in {place}.",
        "A customer is disputing a payment in {place}.",
        "A guest requested an invoice in {place}.",
        "A refund request was received in {place}.",
        "An unexpected charge appears on a bill in {place}.",
        "A payment was not recorded in {place}.",
        "A card payment failed in {place}.",
        "A guest needs clarification about a service charge in {place}.",
        "An incorrect room charge appears on a bill in {place}.",
        "A guest has a question about a deposit in {place}.",
        "A payment receipt is required in {place}.",
        "A guest disputes a minibar charge in {place}.",
        "The invoice total is incorrect in {place}.",
        "A guest requested a billing breakdown in {place}.",
        "A refund has not appeared in {place}.",
        "A payment transaction has an error in {place}.",
        "A customer needs help understanding a bill in {place}.",
        "A room charge appears twice in {place}.",
        "A hotel payment needs to be reviewed in {place}."
    ],

    "Reservations": [
        "The guest cannot find a reservation in {place}.",
        "A booking confirmation has not arrived in {place}.",
        "A customer wants to change booking dates in {place}.",
        "A room reservation is requested in {place}.",
        "The booking system shows an incorrect check-in date in {place}.",
        "A guest wants to cancel a reservation in {place}.",
        "A reservation appears under the wrong name in {place}.",
        "A customer wants to extend a stay in {place}.",
        "A guest is asking about room availability in {place}.",
        "The reservation details are incorrect in {place}.",
        "A booking modification is requested in {place}.",
        "A guest wants to confirm a room booking in {place}.",
        "A reservation is missing from the system in {place}.",
        "A customer wants to change the room type in {place}.",
        "A guest has questions about a booking in {place}.",
        "A reservation confirmation needs resending in {place}.",
        "A guest wants to shorten a stay in {place}.",
        "The booking dates are incorrect in {place}.",
        "A group reservation needs assistance in {place}.",
        "A guest wants to check booking status in {place}."
    ]
}

rows = []

for category, category_templates in templates.items():
    for template_number, template in enumerate(category_templates, start=1):

        # Each template gets its own permanent group ID.
        template_id = f"{category.replace(' ', '_')}_{template_number:02d}"

        # Generate ten variations without repeating locations
        # within this template.
        selected_locations = random.sample(locations, 10)

        for place in selected_locations:
            description = template.format(place=place)

            rows.append({
                "ticket_description": description,
                "category": category,
                "template_id": template_id
            })

df = pd.DataFrame(rows)

# Shuffle rows without changing their template IDs.
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("=" * 60)
print("HOTELOPS AI - V3 DATASET GENERATED")
print("=" * 60)

print("Total tickets:", len(df))
print("Categories:", df["category"].nunique())
print("Unique templates:", df["template_id"].nunique())

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nTemplates per category:")
print(df.groupby("category")["template_id"].nunique())

print("\nExamples:")
print(df.head(10).to_string(index=False))

print("\nSaved to:", OUTPUT_PATH.resolve())
