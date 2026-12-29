
import pandas as pd
from pathlib import Path

# Synthetic hotel service ticket descriptions
tickets = {
    "Maintenance": [
        "The air conditioner in room 205 is not cooling.",
        "There is a water leak in the bathroom.",
        "The light in the hotel corridor is not working.",
        "The shower water heater is not functioning.",
        "The room door lock is broken.",
        "The electrical socket in the guest room is damaged.",
        "The elevator is making unusual noises.",
        "The television in the room has no power.",
        "The bathroom tap is leaking continuously.",
        "The room air conditioning unit is making noise.",
        "The swimming pool pump is not working.",
        "The hotel generator needs maintenance.",
        "The ceiling light in the restaurant is flickering.",
        "The room window cannot be closed properly.",
        "The water pressure in the bathroom is very low.",
        "The refrigerator in the guest room is not cooling.",
        "The corridor air conditioning is malfunctioning.",
        "The bathroom drainage is blocked.",
        "The hotel boiler is not heating water.",
        "The main entrance automatic door is not opening."
    ],

    "Housekeeping": [
        "The guest room has not been cleaned.",
        "Please provide additional towels in room 302.",
        "The bedsheets need to be changed.",
        "The bathroom needs cleaning.",
        "The guest requires extra pillows.",
        "Room cleaning has not been completed.",
        "The guest needs fresh towels.",
        "The housekeeping team forgot to replace the linen.",
        "The room requires additional toiletries.",
        "The floor in the guest room needs cleaning.",
        "The guest requested a blanket.",
        "The room has not been prepared for arrival.",
        "Please arrange cleaning for room 105.",
        "The guest needs fresh bedsheets.",
        "The housekeeping trolley needs replenishment.",
        "The bathroom towels need replacement.",
        "The room cleaning service is delayed.",
        "The guest requested an extra duvet.",
        "The minibar needs replenishment.",
        "Please arrange room preparation."
    ],

    "IT Support": [
        "The hotel Wi-Fi is not working.",
        "The reception computer cannot connect to the network.",
        "The hotel management software is unavailable.",
        "The restaurant POS terminal cannot process payments.",
        "The printer at reception is not responding.",
        "The hotel server is experiencing an error.",
        "Staff cannot log in to the hotel system.",
        "The reservation application keeps crashing.",
        "The internet connection is very slow.",
        "The payment terminal has lost network connectivity.",
        "The reception computer is not starting.",
        "The hotel email system is unavailable.",
        "The network switch in the office is malfunctioning.",
        "The staff cannot access the shared drive.",
        "The hotel website is displaying an error.",
        "The CCTV monitoring software is not opening.",
        "The barcode scanner is not connecting.",
        "The hotel management application is running slowly.",
        "The Wi-Fi access point in the lobby is offline.",
        "The backup system has reported an error."
    ],

    "Guest Services": [
        "The guest needs assistance with luggage.",
        "Please arrange airport transportation for a guest.",
        "The guest requires information about hotel facilities.",
        "A guest requested assistance with room service.",
        "The guest needs help arranging a taxi.",
        "Please assist the guest with a special request.",
        "A guest is requesting information about local attractions.",
        "The guest needs assistance with a wheelchair.",
        "Please arrange a wake-up call.",
        "The guest has requested a late checkout.",
        "A guest needs help locating a lost item.",
        "The guest requested assistance with luggage delivery.",
        "Please arrange transportation for a hotel guest.",
        "The guest needs information about restaurant opening hours.",
        "A guest requested assistance with an additional service.",
        "The guest needs help with hotel facilities.",
        "Please coordinate a special guest arrangement.",
        "A guest has requested concierge assistance.",
        "The guest needs assistance with a room-related request.",
        "Please arrange support for an arriving guest."
    ],

    "Billing": [
        "The guest was charged twice for the same payment.",
        "The invoice contains an incorrect amount.",
        "A guest is requesting a payment receipt.",
        "The restaurant bill has an incorrect charge.",
        "The card payment was processed but not recorded.",
        "The guest is disputing the room charges.",
        "The final hotel bill contains an error.",
        "A refund has not been processed.",
        "The payment terminal shows an incorrect transaction.",
        "The guest requires a detailed invoice.",
        "The minibar charge appears incorrectly on the bill.",
        "The restaurant payment was duplicated.",
        "The guest is asking about an additional service charge.",
        "The billing system generated an incorrect receipt.",
        "The deposit amount is missing from the invoice.",
        "The guest is requesting clarification about taxes.",
        "The payment record does not match the invoice.",
        "A refund request needs to be reviewed.",
        "The checkout bill contains a duplicate charge.",
        "The finance department needs to verify a payment."
    ],

    "Reservations": [
        "The guest wants to modify an existing reservation.",
        "A booking confirmation has not been received.",
        "The reservation system cannot find a booking.",
        "The guest wants to extend the hotel stay.",
        "A reservation needs to be cancelled.",
        "The room booking dates are incorrect.",
        "The guest wants to change the room type.",
        "A booking has been duplicated in the system.",
        "The guest wants to check reservation availability.",
        "The reservation details are incorrect.",
        "The hotel booking confirmation contains an error.",
        "A guest needs to update the arrival date.",
        "The reservation system is showing incorrect availability.",
        "The guest wants to change the number of occupants.",
        "A reservation request needs confirmation.",
        "The booking record is missing from the system.",
        "The guest wants to modify the departure date.",
        "The room reservation has the wrong guest details.",
        "A booking amendment has not been updated.",
        "The guest needs assistance with a reservation."
    ]
}

# Convert descriptions into a DataFrame
rows = []

for category, descriptions in tickets.items():
    for description in descriptions:
        rows.append({
            "ticket_description": description,
            "category": category
        })

df = pd.DataFrame(rows)

# Shuffle the dataset reproducibly
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset
output_path = Path(__file__).resolve().parent.parent / "data" / "synthetic_tickets.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("HotelOps AI dataset generated successfully!")
print(f"Total tickets: {len(df)}")
print(f"Categories: {df['category'].nunique()}")
print("\nCategory distribution:")
print(df["category"].value_counts())
print(f"\nSaved to: {output_path}")
