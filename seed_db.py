from database import get_connection
from datetime import date, timedelta

HOTELS = [
    (
        "HOTEL_001",
        "The Taj Mahal Palace",
        "Mumbai",
        "Apollo Bunder, Mumbai, Maharashtra",
        5
    ),
    (
        "HOTEL_002",
        "Marquito's Guest House",
        "Panaji",
        "Panaji, Goa",
        3
    ),
    (
        "HOTEL_003",
        "Brunton Boatyard – CGH Earth",
        "Fort Kochi",
        "Fort Kochi, Kerala",
        5
    )
]

ROOM_TYPES = [
    # HOTEL_001 - The Taj Mahal Palace
    (
        "HOTEL_001",
        "Superior Room",
        2,
        "Contemporary entry-level luxury room in the Tower Wing (approx. 28 sq m) with city or partial sea views, marble bathroom, and 24-hour in-room dining.",
    ),
    (
        "HOTEL_001",
        "Luxury Room",
        3,
        "Classic heritage room in the 1903 Palace Wing (33 sq m) with a King bed, Italian marble bathroom, and poolside, city, or Arabian Sea views.",
    ),
    (
        "HOTEL_001",
        "Taj Club Room",
        2,
        "Higher-floor Palace Wing room (37 sq m) with a King bed, city or Arabian Sea views, personalized butler service, and exclusive Taj Club Lounge access.",
    ),
    (
        "HOTEL_001",
        "Executive Suite",
        3,
        "One-bedroom Palace Wing suite (70 sq m) with a King bed, separate living area, downtown Mumbai views, 24-hour butler service, and Taj Club Lounge privileges.",
    ),
    (
        "HOTEL_001",
        "Grand Luxury Suite",
        3,
        "Individually themed one-bedroom Palace Wing suite (121 sq m) with a King bed, living and dining areas, Arabian Sea views, and 24-hour butler service.",
    ),
    (
        "HOTEL_001",
        "The Tata Suite",
        3,
        "Flagship presidential heritage suite overlooking the Arabian Sea and Gateway of India, featuring multi-room living and dining spaces and a dedicated butler team.",
    ),

    # HOTEL_002 - Marquito's Guest House
    (
        "HOTEL_002",
        "Standard Double Room",
        2,
        "Compact, air-conditioned room (approx. 14–16 sq m) with a double or twin beds, private en-suite shower bathroom, work desk, and free Wi-Fi.",
    ),
    (
        "HOTEL_002",
        "Deluxe Double Room",
        3,
        "Spacious heritage-style room (approx. 18–22 sq m) with a queen or double bed, split air conditioning, private bathroom, seating nook, and kitchenette in select units.",
    ),
    (
        "HOTEL_002",
        "Double Room with Balcony",
        3,
        "Upgraded air-conditioned room (approx. 20–24 sq m) featuring a double bed, private en-suite bathroom, and a wrought-iron balcony overlooking Rua 31 de Janeiro.",
    ),
    (
        "HOTEL_002",
        "Family / Triple Room",
        4,
        "Multi-bed family unit (approx. 26–32 sq m) with air conditioning, private bathroom, work desk, refrigerator, and kitchenette in select units.",
    ),

    # HOTEL_003 - Brunton Boatyard – CGH Earth
    (
        "HOTEL_003",
        "Standard Non Sea-Facing Room",
        2,
        "Quiet colonial-style room (approx. 31 sq m) overlooking the garden or town side, with a King or double bed, ceiling fan, bathtub, and free Wi-Fi.",
    ),
    (
        "HOTEL_003",
        "Standard Sea-Facing Room",
        3,
        "Spacious waterfront room (31–36 sq m) with a four-poster King bed, private patio or balcony, and a sea-view bathroom overlooking Cochin harbour.",
    ),
    (
        "HOTEL_003",
        "Deluxe Sea-Facing Suite",
        4,
        "Expansive waterfront suite (approx. 72 sq m) featuring a King four-poster bedroom, separate living and dining areas, pantry, two bathrooms, and a private harbour-view balcony.",
    ),
    (
        "HOTEL_003",
        "Heritage Harbour Presidential Suite",
        4,
        "Top-tier suite configuration (approx. 110 sq m, sample tier) with a master King bedroom, grand parlour, formal dining area, and 180-degree harbour views.",
    ),
]

ROOM_BASE_RATES = {
    "Superior Room": 18000,
    "Luxury Room": 25000,
    "Taj Club Room": 35000,
    "Executive Suite": 65000,
    "Grand Luxury Suite": 120000,
    "The Tata Suite": 300000,

    "Standard Double Room": 2500,
    "Deluxe Double Room": 3500,
    "Double Room with Balcony": 4000,
    "Family / Triple Room": 5500,

    "Standard Non Sea-Facing Room": 12000,
    "Standard Sea-Facing Room": 16000,
    "Deluxe Sea-Facing Suite": 28000,
    "Heritage Harbour Presidential Suite": 45000
}

def seed_hotels():
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO hotels (
                hotel_id,
                hotel_name,
                location,
                address,
                star_rating
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            HOTELS
        )

    print("Hotel data inserted successfully!")

def seed_room_types():
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO room_types (
                hotel_id,
                room_name,
                capacity,
                description
            )
            VALUES (?, ?, ?, ?)
            """,
            ROOM_TYPES
        )

    print("Room types inserted successfully!")

def seed_room_inventory():
    with get_connection() as conn:
        room_types = conn.execute(
            "SELECT room_type_id, hotel_id FROM room_types"
        ).fetchall()

        inventory_data = []

        start_date = date.today() + timedelta(days=1)

        for room_type_id, hotel_id in room_types:

            # Synthetic room counts for demonstration
            total_rooms = {
                "HOTEL_001": 5,
                "HOTEL_002": 3,
                "HOTEL_003": 4
            }[hotel_id]

            for day in range(30):
                current_date = (
                    start_date + timedelta(days=day)
                ).isoformat()

                available_rooms = max(
                    0, total_rooms - (day % 3)
                )

                inventory_data.append((
                    room_type_id,
                    current_date,
                    total_rooms,
                    available_rooms
                ))

        conn.executemany(
            """
            INSERT OR IGNORE INTO room_inventory (
                room_type_id,
                date,
                total_rooms,
                available_rooms
            )
            VALUES (?, ?, ?, ?)
            """,
            inventory_data
        )

    print("Room inventory inserted successfully!")

def seed_room_rates():
    with get_connection() as conn:
        room_types = conn.execute(
            "SELECT room_type_id, room_name FROM room_types"
        ).fetchall()

        rate_data = []

        start_date = date.today() + timedelta(days=1)

        for room_type_id, room_name in room_types:
            base_rate = ROOM_BASE_RATES[room_name]

            for day in range(30):
                current_date = (
                    start_date + timedelta(days=day)
                ).isoformat()

                # Illustrative weekend pricing
                current_day = start_date + timedelta(days=day)
                price = (
                    base_rate * 1.15
                    if current_day.weekday() >= 5
                    else base_rate
                )

                rate_data.append((
                    room_type_id,
                    current_date,
                    price
                ))

        conn.executemany(
            """
            INSERT OR IGNORE INTO room_rates (
                room_type_id,
                date,
                price_per_night
            )
            VALUES (?, ?, ?)
            """,
            rate_data
        )

    print("Room rates inserted successfully!")


if __name__ == "__main__":
    seed_hotels()
    seed_room_types()
    seed_room_inventory()
    seed_room_rates()
