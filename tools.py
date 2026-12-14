from datetime import datetime
from typing import Optional

from langchain_core.tools import tool
from database import get_connection

# ========== TOOLS ========================
@tool
def search_hotels(
    hotel_name: Optional[str] = None,
    location: Optional[str] = None,
    star_rating: Optional[int] = None
):
    """
    Find hotels using hotel name, location, or star rating.

    Use this tool when the user wants to discover or search for hotels.
    All filters are optional and can be combined.

    Returns matching hotel details.
    """

    query = """
        SELECT hotel_id, hotel_name, location, star_rating
        FROM hotels
    """

    conditions = []
    params = []

    if hotel_name:
        conditions.append("hotel_name LIKE ?")
        params.append(f"%{hotel_name}%")

    if location:
        conditions.append("location LIKE ?")
        params.append(f"%{location}%")

    if star_rating is not None:
        if not 1 <= star_rating <= 5:
            return {"error": "Star rating must be between 1 and 5."}

        conditions.append("star_rating = ?")
        params.append(star_rating)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY hotel_name"

    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)

            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description]

            results = [
                dict(zip(columns, row))
                for row in rows
            ]

            return results if results else {
                "message": "No matching hotels found."
            }

    except Exception as e:
        return {"error": f"Hotel search failed: {str(e)}"}

@tool
def check_availability(
    hotel_name: str,
    room_name: str,
    check_in: str,
    check_out: str,
    rooms_required: int = 1
):
    """
    Check whether a specific room category is available at a hotel
    for the requested check-in and check-out dates.

    Use this tool only when the user asks about room availability.

    Dates must be in DD-MM-YYYY format.
    Rooms required defaults to 1.
    """

    try:
        check_in = datetime.strptime(
            check_in, "%d-%m-%Y"
        ).date().isoformat()

        check_out = datetime.strptime(
            check_out, "%d-%m-%Y"
        ).date().isoformat()

        if check_out <= check_in:
            return {"error": "Check-out must be after check-in."}

        query = """
            SELECT ri.available_rooms
            FROM hotels h
            JOIN room_types rt
                ON h.hotel_id = rt.hotel_id
            JOIN room_inventory ri
                ON rt.room_type_id = ri.room_type_id
            WHERE h.hotel_name LIKE ?
            AND rt.room_name LIKE ?
            AND ri.date >= ?
            AND ri.date < ?
        """

        with get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute(
                query,
                (
                    f"%{hotel_name}%",
                    f"%{room_name}%",
                    check_in,
                    check_out
                )
            )

            results = cursor.fetchall()

        if not results:
            return {
                "available": False,
                "message": "No inventory found for the requested dates."
            }

        available = all(
            row[0] >= rooms_required for row in results
        )

        return {
            "available": available,
            "hotel": hotel_name,
            "room_type": room_name,
            "rooms_required": rooms_required,
            "message": (
                "Rooms are available."
                if available
                else "Insufficient rooms available."
            )
        }

    except ValueError:
        return {
            "error": "Invalid date format. Use DD-MM-YYYY."
        }

    except Exception as e:
        return {"error": str(e)}

@tool
def get_room_price(
    hotel_name: str,
    room_name: str
):
    """
    Retrieve the nightly price of a specific room category at a hotel.
    Use this tool when the user asks about room prices or rates.
    Returns the price per night in INR.
    """

    try:
        query = """
        SELECT h.hotel_name, rt.room_name, ri.price_per_night
        FROM hotels h
        JOIN room_types rt ON h.hotel_id = rt.hotel_id
        JOIN room_inventory ri ON rt.room_type_id = ri.room_type_id
        WHERE h.hotel_name LIKE ?
        AND rt.room_name LIKE ?
        LIMIT 1
        """

        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                query,
                (f"%{hotel_name}%", f"%{room_name}%")
            )
            result = cursor.fetchone()

        if not result:
            return {"message": "No matching hotel or room category found."}

        return {
            "hotel": result[0],
            "room_type": result[1],
            "price_per_night": result[2],
            "currency": "INR"
        }

    except Exception as e:
        return {"error": f"Price lookup failed: {str(e)}"}

@tool
def book_room(
    hotel_name: str,
    room_name: str,
    check_in: str,
    check_out: str,
    rooms_required: int = 1
):
    """
    Book a specified number of rooms at a hotel for a date range.

    Use this tool only when the user explicitly requests a booking.
    Do not use it for availability checks.

    Checks availability, creates a booking, and updates room inventory.
    Dates must be in DD-MM-YYYY format.
    Rooms required defaults to 1.
    """

    try:
        check_in = datetime.strptime(
            check_in, "%d-%m-%Y"
        ).date().isoformat()

        check_out = datetime.strptime(
            check_out, "%d-%m-%Y"
        ).date().isoformat()

        if check_out <= check_in:
            return {"error": "Check-out must be afer check-in."}

        with get_connection() as conn:

            # Find room category
            query = """
            SELECT rt.room_type_id, rt.room_name, h.hotel_name
            FROM hotels h
            JOIN room_types rt ON h.hotel_id = rt.hotel_id
            WHERE h.hotel_name LIKE ?
            AND rt.room_name LIKE ?
            """

            cursor = conn.cursor()
            cursor.execute(
                query,
                (f"%{hotel_name}%", f"%{room_name}%")
            )

            result = cursor.fetchone()

            if not result:
                return {"message": "Hotel or room category not found."}

            room_type_id, room_name, hotel_name = result

            # Check availability
            query = """
            SELECT available_rooms
            FROM room_inventory
            WHERE room_type_id = ?
            AND date >= ?
            AND date < ?
            """

            cursor = conn.execute(
                query,
                (room_type_id, check_in, check_out)
            )

            availability = cursor.fetchall()

            if not availability:
                return {"message": "No inventory found for the requested dates."}

            if any(row[0] < rooms_required for row in availability):
                return {
                    "available": False,
                    "message": "Insufficient rooms available."
                }

            # Create booking 
            cursor = conn.execute(
                """
                INSERT INTO bookings (
                    room_type_id,
                    check_in,
                    check_out,
                    rooms_booked
                )
                VALUES (?, ?, ?, ?)
                """,
                (room_type_id, check_in, check_out, rooms_required)
            )

            booking_id = cursor.lastrowid

            conn.execute(
                """
                UPDATE room_inventory
                SET available_rooms = available_rooms - ?
                WHERE room_type_id = ?
                AND date >= ?
                AND date < ?
                """,
                (rooms_required, room_type_id, check_in, check_out)
            )

            return {
                "booking_id": booking_id,
                "hotel": hotel_name,
                "room_type": room_name,
                "check_in": check_in,
                "check_out": check_out,
                "rooms_booked": rooms_required,
                "status": "Confirmed",
                "message": "Booking confirmed successfully."
            }

    except ValueError:
        return {"error": "Invalid date format. Use DD-MM-YYYY."}

    except Exception as e:
        return {"error": f"Booking failed: {str(e)}"}
