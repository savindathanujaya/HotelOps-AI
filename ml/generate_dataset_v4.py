
import random
from pathlib import Path

import pandas as pd

random.seed(42)

OUTPUT_PATH = Path("data/synthetic_tickets_v4.csv")

# Each template is independently authored.
# Two descriptions are generated for each template.
templates = {
    "Maintenance": [
        "The air conditioner is not cooling the guest room.",
        "Water is leaking from the bathroom ceiling.",
        "The bedroom light switch is broken.",
        "The shower is producing only cold water.",
        "The electronic door lock is not accepting room cards.",
        "The television screen remains completely black.",
        "The room heater is not producing any heat.",
        "The bathroom drainage is blocked.",
        "The refrigerator is making an unusual noise.",
        "An electrical socket is sparking.",
        "The air conditioning unit is leaking water.",
        "The toilet keeps overflowing after flushing.",
        "The ceiling fan has stopped working.",
        "The water pressure in the shower is extremely low.",
        "The balcony door handle has come loose.",
        "The corridor lighting has stopped working.",
        "The elevator is not responding to floor buttons.",
        "A pipe has burst near the laundry area.",
        "The hot water supply has stopped throughout the floor.",
        "The room window cannot be opened.",
        "The bathroom exhaust fan is not operating.",
        "The bedside power outlet is damaged.",
        "The wardrobe door has come off its hinges.",
        "The swimming pool pump is not functioning.",
        "The kitchen dishwasher is leaking water.",
        "The restaurant refrigerator is not maintaining temperature.",
        "The boiler is showing a maintenance warning.",
        "The emergency exit door is not closing properly.",
        "The air conditioning makes a loud vibrating noise.",
        "The bathroom tap continues dripping when closed.",
        "The room safe is not opening with its code.",
        "The fire alarm panel displays a technical fault.",
        "The water heater is making unusual sounds.",
        "The guest room ceiling has a visible water stain.",
        "The staircase handrail has become loose.",
        "The laundry washing machine is not starting.",
        "The kitchen oven is not heating correctly.",
        "The room door closer is damaged.",
        "The bathroom mirror has become detached.",
        "The drainage system is producing a bad smell.",
        "The generator is showing a warning indicator.",
        "The conference room projector power supply is faulty.",
        "The kitchen ventilation system has stopped.",
        "The guest room carpet has been damaged by a water leak.",
        "The main entrance automatic door is stuck.",
        "The water supply valve is leaking.",
        "The elevator doors are not closing correctly.",
        "The restaurant air conditioning is not working.",
        "The room thermostat does not change the temperature.",
        "A maintenance technician is needed to inspect a damaged ceiling."
    ],

    "Housekeeping": [
        "The guest has requested two additional bath towels.",
        "The room has not been cleaned after checkout.",
        "The bedsheets need to be replaced.",
        "The bathroom floor has not been mopped.",
        "The guest would like an extra pillow.",
        "The used blankets need to be changed.",
        "The housekeeping team missed the scheduled room cleaning.",
        "The waste bin has not been emptied.",
        "The guest needs additional shampoo and soap.",
        "The bathroom towels are stained.",
        "The guest has requested fresh drinking glasses.",
        "The bed needs to be remade.",
        "The room carpet needs vacuuming.",
        "The guest has requested an additional blanket.",
        "The bathroom toiletries need replenishment.",
        "The room has dust on the furniture.",
        "The guest would like the minibar area cleaned.",
        "The bathroom needs a complete cleaning.",
        "The housekeeping trolley needs fresh linen.",
        "The guest has reported dirty bedsheets.",
        "The floor has not been swept.",
        "The guest needs a replacement bath mat.",
        "The room has not received its daily cleaning service.",
        "The guest requested fresh towels after using the swimming pool.",
        "The housekeeping team needs to collect used linen.",
        "The guest has requested a baby cot to be prepared.",
        "The room needs to be prepared for an arriving guest.",
        "The guest has reported dust underneath the bed.",
        "The bathroom mirror needs cleaning.",
        "The guest needs additional hangers in the wardrobe.",
        "The room service cleaning checklist has not been completed.",
        "The guest has requested fresh pillowcases.",
        "The public restroom needs cleaning.",
        "The conference room needs to be cleaned after an event.",
        "The restaurant tables need cleaning after service.",
        "The guest has requested a replacement duvet.",
        "The room needs additional toilet paper.",
        "The housekeeping staff need to remove used room-service dishes.",
        "The guest has reported an unpleasant smell from the bedsheets.",
        "The guest wants the room cleaned before the afternoon.",
        "The bathroom soap dispenser needs refilling.",
        "The guest has requested a fresh set of toiletries.",
        "The corridor carpet needs vacuuming.",
        "The guest needs an additional mattress.",
        "The room curtains need cleaning.",
        "The housekeeping team needs to prepare a vacant room.",
        "The guest has requested replacement towels.",
        "The room cleaning status has not been updated.",
        "The guest needs the bed linen changed during their stay.",
        "The housekeeping supervisor needs to inspect a room cleaning issue."
    ],

    "IT Support": [
        "The hotel Wi-Fi network is unavailable.",
        "The reception computer has frozen.",
        "The property management system cannot be opened.",
        "The front desk printer is not responding.",
        "A receptionist cannot log into their account.",
        "The payment terminal has lost its network connection.",
        "The staff email application is not loading.",
        "The hotel booking software keeps crashing.",
        "The guest cannot connect to the wireless network.",
        "The network connection is very slow on the second floor.",
        "The employee account has been locked.",
        "The room key-card encoder is not connecting to the computer.",
        "The reservation database is showing an error.",
        "The office computer cannot access shared files.",
        "The reception monitor is not displaying an image.",
        "The network printer is showing an offline status.",
        "The hotel website is not loading on the office computer.",
        "The staff member needs their password reset.",
        "The internet connection keeps disconnecting.",
        "The hotel telephone management software is unavailable.",
        "The card payment system cannot communicate with the server.",
        "The computer at reception is running extremely slowly.",
        "The hotel application displays an unexpected error.",
        "The staff cannot access the shared drive.",
        "The wireless access point has stopped broadcasting.",
        "The email server is rejecting outgoing messages.",
        "The reservation application is not synchronising.",
        "The barcode scanner is not recognised by the computer.",
        "The CCTV monitoring workstation has stopped responding.",
        "The employee cannot access the hotel intranet.",
        "The backup server is reporting a storage error.",
        "The conference room computer cannot connect to the projector.",
        "The hotel network switch is showing a fault.",
        "The guest cannot access the internet using their laptop.",
        "The front desk software is not saving changes.",
        "The staff computer keeps restarting unexpectedly.",
        "The hotel Wi-Fi password is not being accepted.",
        "The office scanner is not sending scanned documents.",
        "The database server is not responding to requests.",
        "The hotel management application is displaying incorrect data.",
        "The staff member cannot access their work email.",
        "The network connection in the restaurant has failed.",
        "The room television cannot connect to the hotel streaming service.",
        "The access control software is not responding.",
        "The IT team needs to configure a new staff workstation.",
        "The hotel server has become unavailable.",
        "The reception computer cannot connect to the network.",
        "The employee is receiving an authentication error.",
        "The printer driver is missing from the office computer.",
        "The hotel software requires technical troubleshooting."
    ],

    "Guest Services": [
        "The guest needs assistance carrying their luggage.",
        "A guest has requested a taxi to the airport.",
        "The visitor wants directions to a nearby attraction.",
        "A guest needs help arranging airport transportation.",
        "The guest wants information about the hotel's facilities.",
        "A visitor needs assistance contacting the concierge.",
        "The guest has requested a wake-up call.",
        "A guest wants recommendations for local restaurants.",
        "The guest needs help arranging a sightseeing tour.",
        "A visitor wants information about local transport.",
        "The guest needs assistance recovering a lost personal item.",
        "A guest has requested help carrying shopping bags.",
        "The visitor wants directions to the nearest pharmacy.",
        "The guest needs assistance arranging a special celebration.",
        "A guest has requested information about nearby attractions.",
        "The guest wants help booking a local tour.",
        "A visitor needs assistance with wheelchair arrangements.",
        "The guest has requested a porter to collect their luggage.",
        "A guest wants information about hotel check-out procedures.",
        "The visitor needs help contacting a local transport provider.",
        "The guest has requested assistance with a general enquiry.",
        "A guest wants to know where the hotel fitness centre is located.",
        "The visitor needs directions to the hotel restaurant.",
        "A guest has requested help arranging a birthday surprise.",
        "The guest needs information about local sightseeing services.",
        "A visitor wants assistance finding a nearby shopping centre.",
        "The guest has requested a car to visit the city.",
        "A guest needs help arranging transportation for a family member.",
        "The visitor wants information about the hotel's recreational facilities.",
        "The guest has requested assistance with a mobility requirement.",
        "A guest wants to speak with the hotel concierge.",
        "The visitor needs information about local cultural activities.",
        "A guest has requested help arranging a guided excursion.",
        "The guest needs assistance with their travel arrangements.",
        "A visitor wants directions to the nearest hospital.",
        "The guest has requested help locating their tour guide.",
        "A guest wants information about public transport routes.",
        "The visitor needs help arranging a shuttle service.",
        "The guest has requested a porter for their departure.",
        "A guest needs assistance with a general hotel service request.",
        "The visitor wants information about nearby tourist attractions.",
        "The guest has requested help arranging a restaurant recommendation.",
        "A guest needs assistance with a special accessibility request.",
        "The visitor wants to know how to contact the hotel concierge.",
        "The guest has requested help arranging a local excursion.",
        "A guest needs information about available hotel services.",
        "The visitor has asked for assistance with a travel enquiry.",
        "The guest needs help arranging transport to the railway station.",
        "A guest has requested information about local events.",
        "The guest needs general assistance from the guest relations team."
    ],

    "Billing": [
        "The guest says the room charge appears twice on the invoice.",
        "A customer has disputed an incorrect payment.",
        "The final bill contains an unexpected restaurant charge.",
        "The guest has requested a copy of their invoice.",
        "A refund has not appeared on the customer's account.",
        "The payment terminal rejected the guest's card.",
        "The guest says the deposit was not deducted from the final bill.",
        "The invoice contains an incorrect minibar charge.",
        "A customer wants an explanation of the service charge.",
        "The guest has been charged for an extra night incorrectly.",
        "The payment receipt has not been issued.",
        "The guest disputes the amount charged for laundry services.",
        "A duplicate transaction appears on the payment statement.",
        "The customer says their card was charged after cancellation.",
        "The guest has requested a detailed breakdown of the bill.",
        "The room rate on the invoice differs from the confirmed rate.",
        "The customer wants to know the status of a refund.",
        "A payment was received but is missing from the hotel account.",
        "The guest disputes an additional cleaning fee.",
        "The invoice has an incorrect tax amount.",
        "The customer says the total amount is higher than expected.",
        "A guest has requested a receipt for a completed payment.",
        "The hotel account shows an unpaid balance despite payment.",
        "The guest has been charged for services they did not use.",
        "The customer wants clarification about a deposit deduction.",
        "The payment transaction appears to have been processed twice.",
        "The guest disputes the cost of room service.",
        "A billing adjustment is required for an incorrect room rate.",
        "The customer cannot understand the charges on the invoice.",
        "The guest says their refund amount is incorrect.",
        "The restaurant bill was added to the wrong room account.",
        "The customer has questioned a late checkout fee.",
        "A card payment is showing as pending.",
        "The guest wants a corrected invoice.",
        "The hotel account has recorded an incorrect payment amount.",
        "The customer says the deposit has not been returned.",
        "The guest has been billed for a cancelled service.",
        "The invoice includes an incorrect minibar transaction.",
        "The customer is asking about a payment confirmation.",
        "The guest disputes a charge made during their stay.",
        "The payment receipt contains the wrong amount.",
        "The customer has reported an unexpected currency conversion charge.",
        "The room account contains a duplicate restaurant transaction.",
        "The guest wants an explanation of the tax calculation.",
        "A payment reversal has not been reflected in the account.",
        "The guest says they paid but the bill remains outstanding.",
        "The customer wants to challenge an incorrect invoice entry.",
        "A refund request has been submitted for an overpayment.",
        "The guest has been charged the wrong accommodation rate.",
        "The finance team needs to review a disputed hotel bill."
    ],

    "Reservations": [
        "The guest cannot find their confirmed reservation.",
        "A booking confirmation email has not arrived.",
        "The customer wants to change their arrival date.",
        "A guest wants to cancel an existing booking.",
        "The reservation system shows the wrong departure date.",
        "The guest wants to extend their current reservation.",
        "A booking has been recorded under an incorrect name.",
        "The customer wants to reserve an additional room.",
        "The guest is asking whether a room is available next weekend.",
        "The reservation details do not match the customer's confirmation.",
        "A customer wants to change their room category.",
        "The guest needs a copy of their booking confirmation.",
        "A reservation is missing from the hotel booking system.",
        "The customer wants to shorten their planned stay.",
        "The guest wants to check the status of a reservation.",
        "A booking modification request has been received.",
        "The customer wants to add another person to the reservation.",
        "The guest says the booking dates are incorrect.",
        "A group booking needs to be arranged for a conference.",
        "The guest wants to confirm their room availability.",
        "The customer wants to move their reservation to another date.",
        "A reservation was created for the wrong room type.",
        "The guest wants to request an early arrival as part of their booking.",
        "The booking confirmation contains an incorrect guest name.",
        "The customer wants to reserve adjoining rooms.",
        "The guest needs assistance with an online booking.",
        "A customer wants to check whether their cancellation was recorded.",
        "The reservation system has not updated a booking change.",
        "The guest wants to book an additional night.",
        "A reservation request has not received a confirmation.",
        "The customer wants to change the number of guests on a booking.",
        "The guest wants to transfer a reservation to another person.",
        "A booking appears twice in the reservation system.",
        "The customer wants to enquire about room availability.",
        "The guest has not received their booking reference.",
        "The reservation shows the wrong check-in date.",
        "The customer wants to make a booking for a family holiday.",
        "A guest wants to request a non-smoking room when booking.",
        "The customer needs assistance modifying a group reservation.",
        "The guest wants to confirm whether their booking is active.",
        "The reservation was assigned to the wrong arrival date.",
        "The guest wants to add a child to an existing reservation.",
        "A customer wants to change the lead guest on a booking.",
        "The hotel has not received the guest's online reservation.",
        "The guest wants to request a different room type.",
        "The customer needs help completing a reservation.",
        "The booking system is showing an incorrect reservation status.",
        "A guest wants to cancel one room from a multiple-room booking.",
        "The customer wants to check the availability of a family room.",
        "The reservations team needs to investigate a booking discrepancy."
    ]
}

rows = []

for category, category_templates in templates.items():
    for number, template in enumerate(category_templates, start=1):

        template_id = f"{category.replace(' ', '_')}_{number:02d}"

        # Two wording variants, both assigned to the same group.
        variants = [
            template,
            "Please assist with this request: " + template
        ]

        for description in variants:
            rows.append({
                "ticket_description": description,
                "category": category,
                "template_id": template_id
            })

df = pd.DataFrame(rows)

# Shuffle while preserving the template IDs.
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("=" * 60)
print("HOTELOPS AI - V4 DATASET GENERATED")
print("=" * 60)

print("Total tickets:", len(df))
print("Categories:", df["category"].nunique())
print("Unique template groups:", df["template_id"].nunique())

print("\nCategory distribution:")
print(df["category"].value_counts().sort_index())

print("\nTemplates per category:")
print(df.groupby("category")["template_id"].nunique().sort_index())

print("\nDuplicate descriptions:", df["ticket_description"].duplicated().sum())

print("\nExample records:")
print(df.head(10).to_string(index=False))

print("\nSaved to:", OUTPUT_PATH.resolve())
