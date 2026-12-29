
import random
from pathlib import Path

import pandas as pd

random.seed(42)

OUTPUT_PATH = Path("data/synthetic_tickets_v2.csv")

templates = {
    "Maintenance": [
        "The air conditioner in {location} is not working.",
        "There is a water leak in {location}.",
        "The light in {location} is broken.",
        "The shower in {location} has no hot water.",
        "The door lock in {location} is not functioning.",
        "The television in {location} will not turn on.",
        "The room heater is not producing heat.",
        "A guest reported a plumbing problem in {location}.",
        "The elevator is making unusual noises.",
        "The bathroom tap is leaking in {location}.",
        "The refrigerator in {location} is not cooling.",
        "There is a problem with the electrical socket.",
        "The room's air conditioning is making a loud noise.",
        "The toilet is blocked in {location}.",
        "A maintenance inspection is needed for {location}.",
        "The ceiling fan is not rotating.",
        "The water pressure in the bathroom is very low.",
        "The window handle is damaged in {location}.",
        "The corridor lights are not working.",
        "A guest reported a broken furniture item in {location}."
    ],
    "Housekeeping": [
        "The guest requested extra towels for {location}.",
        "The room needs cleaning before the guest returns.",
        "Fresh bedsheets are required in {location}.",
        "The bathroom has not been cleaned properly.",
        "Please arrange room cleaning for {location}.",
        "The guest needs additional pillows.",
        "There is a request for clean blankets.",
        "The room service team needs to replace used towels.",
        "The guest reported that the floor is dirty.",
        "Please provide toiletries to {location}.",
        "The guest needs a fresh set of bed linen.",
        "The waste bin needs to be emptied.",
        "A housekeeping inspection is requested.",
        "The guest asked for an additional blanket.",
        "Please clean the bathroom in {location}.",
        "The room has not received its scheduled cleaning.",
        "The guest needs more soap and shampoo.",
        "Please replace the dirty towels in {location}.",
        "A housekeeping cart is needed on the floor.",
        "The guest requested a room refresh."
    ],
    "IT Support": [
        "The Wi-Fi is not working in {location}.",
        "The guest cannot connect to the hotel network.",
        "The reception computer is not responding.",
        "The hotel booking system is unavailable.",
        "The printer at reception is not printing.",
        "The staff member cannot log in to the system.",
        "The payment terminal has lost its connection.",
        "The network connection keeps disconnecting.",
        "The guest cannot access the internet.",
        "The hotel software displays an error message.",
        "The front desk computer has frozen.",
        "The employee forgot their system password.",
        "The wireless network is very slow.",
        "The room television cannot connect to streaming services.",
        "The card reader is not communicating with the computer.",
        "The email system is unavailable.",
        "The staff account is locked.",
        "The network printer is offline.",
        "The hotel application is crashing.",
        "The internet connection is down on this floor."
    ],
    "Guest Services": [
        "The guest needs assistance with their luggage.",
        "Please arrange a taxi for the guest.",
        "The guest is asking for directions to a nearby attraction.",
        "A guest needs help arranging airport transport.",
        "The guest requested information about hotel facilities.",
        "Please assist the guest with a special request.",
        "The guest needs help contacting the concierge.",
        "A guest is asking about local sightseeing options.",
        "Please arrange a wake-up call for the guest.",
        "The guest needs assistance carrying their bags.",
        "A visitor is asking for information about check-out.",
        "The guest would like help arranging transportation.",
        "Please assist with a guest's general enquiry.",
        "The guest needs help finding the hotel restaurant.",
        "A guest requested assistance with accessibility arrangements.",
        "The guest wants information about nearby services.",
        "Please help the guest with a lost property enquiry.",
        "A guest needs assistance arranging a tour.",
        "The guest has a general service request.",
        "Please arrange porter assistance for the guest."
    ],
    "Billing": [
        "The guest says they were charged twice.",
        "There is an incorrect amount on the guest bill.",
        "The customer is disputing a payment.",
        "The guest requested a copy of their invoice.",
        "A refund request has been submitted.",
        "The final bill contains an unexpected charge.",
        "The guest says a payment was not recorded.",
        "The card payment appears to have failed.",
        "The customer wants clarification about a service charge.",
        "The invoice contains an incorrect room charge.",
        "The guest is asking about their deposit.",
        "A payment receipt needs to be issued.",
        "The guest disputes the minibar charge.",
        "The total amount on the invoice is incorrect.",
        "The guest requested a billing breakdown.",
        "A refund has not appeared on the guest's account.",
        "The payment terminal shows a transaction error.",
        "The customer needs help understanding the bill.",
        "The room charge appears twice on the statement.",
        "Please review a disputed hotel payment."
    ],
    "Reservations": [
        "The guest cannot find their reservation.",
        "A booking confirmation has not arrived.",
        "The customer wants to change their booking dates.",
        "The guest requested a room reservation.",
        "The booking system shows an incorrect check-in date.",
        "The guest wants to cancel their reservation.",
        "A reservation appears under the wrong name.",
        "The customer wants to extend their stay.",
        "The guest is asking whether a room is available.",
        "The reservation details are incorrect.",
        "A booking modification request has been received.",
        "The guest wants to confirm their room booking.",
        "The reservation is missing from the hotel system.",
        "The customer wants to change the room type.",
        "The guest has questions about their booking.",
        "A reservation confirmation needs to be resent.",
        "The guest wants to shorten their stay.",
        "The booking dates do not match the guest's request.",
        "The customer needs help with a group reservation.",
        "The guest wants to check the status of a booking."
    ]
}

locations = [
    "room 101", "room 204", "room 305", "room 412",
    "the lobby", "the restaurant", "the reception area",
    "the second floor", "the conference area", "the hotel"
]

prefixes = [
    "", "", "Please help: ", "Urgent request: ",
    "A guest reported that ", "Staff reported that "
]

suffixes = [
    "", "", " Please investigate.", " This needs attention.",
    " The guest is waiting.", " Please arrange assistance."
]

rows = []

for category, category_templates in templates.items():
    for _ in range(200):
        template = random.choice(category_templates)
        location = random.choice(locations)

        description = template.format(location=location)
        description = random.choice(prefixes) + description
        description += random.choice(suffixes)

        rows.append({
            "ticket_description": description,
            "category": category
        })

random.shuffle(rows)

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_PATH, index=False)

print("HotelOps AI - Dataset V2 generated")
print("Total tickets:", len(df))
print("\nCategory distribution:")
print(df["category"].value_counts())
print("\nSaved to:", OUTPUT_PATH.resolve())
