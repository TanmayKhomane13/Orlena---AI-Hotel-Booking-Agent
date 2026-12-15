import time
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

            start_time = time.perf_counter()
            cursor.execute(query, params)

            rows = cursor.fetchall()
            sql_latency = time.perf_counter() - start_time
            columns = [description[0] for description in cursor.description]

            results = [
                dict(zip(columns, row))
                for row in rows
            ]

            print(f"SQL Retrieval Latency: {sql_latency:.4f} seconds")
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

            start_time = time.perf_counter()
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
            sql_latency = time.perf_counter() - start_time

        if not results:
            return {
                "available": False,
                "message": "No inventory found for the requested dates."
            }

        available = all(
            row[0] >= rooms_required for row in results
        )

        print(f"SQL Retrieval Latency: {sql_latency:.4f} seconds")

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

            start_time = time.perf_counter()
            cursor.execute(
                query,
                (f"%{hotel_name}%", f"%{room_name}%")
            )
            result = cursor.fetchone()
            sql_latency = time.perf_counter() - start_time

        if not result:
            return {"message": "No matching hotel or room category found."}

        print(f"SQL Retrieval Latency: {sql_latency:.4f} seconds")
        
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
    Prepare a room booking request after checking availability.

    Use this tool only when the user explicitly requests a booking.
    Does not create a booking or update inventory.
    Dates must be in DD-MM-YYYY format.
    Rooms required defaults to 1.
    """

    try:
        # 1. Validate dates
        check_in = datetime.strptime(
            check_in, "%d-%m-%Y"
        ).date().isoformat()

        check_out = datetime.strptime(
            check_out, "%d-%m-%Y"
        ).date().isoformat()

        if check_out <= check_in:
            return {"error": "Check-out must be afer check-in."}

        if rooms_required < 1:
            return {
                "error": "At least one room must be requested."
            }

        with get_connection() as conn:

            # 2. Find room category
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

            # 3. Check availability and retrieve prices
            query = """
            SELECT date, available_rooms, price_per_night
            FROM room_inventory
            WHERE room_type_id = ?
            AND date >= ?
            AND date < ?
            ORDER BY date
            """

            availability = conn.execute(
                query,
                (room_type_id, check_in, check_out)
            ).fetchall()

            # 4. Validate inventory for every night
            check_in_date = datetime.strptime(
                check_in, "%Y-%m-%d"
            ).date()

            check_out_date = datetime.strptime(
                check_out, "%Y-%m-%d"
            ).date()

            nights = (check_out_date - check_in_date).days

            if len(availability) != nights:
                return {
                    "available": False,
                    "message": "Complete inventory was not found for the requested dates."
                }

            if any(row[1] < rooms_required for row in availability):
                return {
                    "available": False,
                    "message": "Insufficient rooms available."
                }

            # 5. Calculate estimated total price
            total_price = sum(row[2] for row in availability) * rooms_required

            # 6. Return booking details for confirmation
            return {
                "status": "awaiting_confirmation",
                "booking_details": {
                    "room_type_id": room_type_id,
                    "hotel": hotel_name,
                    "room_type": room_name,
                    "check_in": check_in,
                    "check_out": check_out,
                    "rooms_required": rooms_required,
                    "nights": nights,
                    "total_price": total_price
                },
                "message": "Availability confirmed. Awaiting user confirmation."
            }

    except ValueError:
        return {"error": "Invalid date format. Use DD-MM-YYYY."}

    except Exception as e:
        return {"error": f"Booking failed: {str(e)}"}

def confirm_booking(booking_details):
    """
    Complete a prepared booking after explicit user confirmation.
    Rechecks availability and current pricing before updating inventory.
    """

    try:
        room_type_id = booking_details["room_type_id"]
        check_in = booking_details["check_in"]
        check_out = booking_details["check_out"]
        rooms_required = booking_details["rooms_required"]

        with get_connection() as conn:

            # Begin transaction and acquire write lock
            conn.execute("BEGIN IMMEDIATE")

            # 1. Recheck availability and current prices
            query = """
            SELECT date, available_rooms, price_per_night
            FROM room_inventory
            WHERE room_type_id = ?
            AND date >= ?
            AND date < ?
            ORDER BY date
            """

            availability = conn.execute(
                query,
                (room_type_id, check_in, check_out)
            ).fetchall()

            # 2. Validate inventory for every night
            check_in_date = datetime.strptime(
                check_in, "%Y-%m-%d"
            ).date()
            
            check_out_date = datetime.strptime(
                check_out, "%Y-%m-%d"
            ).date()

            nights = (check_out_date - check_in_date).days

            if len(availability) != nights:
                return {
                    "status": "failed",
                    "message": "Booking failed! Inventory is incomplete or has changed."
                }

            if any(row[1] < rooms_required for row in availability):
                return {
                    "status": "failed",
                    "message": "Booking failed! Requested rooms are no longer available."
                }

            # 3. Calculate current total price
            total_price = sum([row[2] for row in availability]) * rooms_required

            # 4. Create booking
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
                (
                    room_type_id,
                    check_in,
                    check_out,
                    rooms_required
                )
            )

            booking_id = cursor.lastrowid

            # 5. Update inventory
            conn.execute(
                """
                UPDATE room_inventory
                SET available_rooms = available_rooms - ?
                WHERE room_type_id = ?
                AND date >= ?
                AND date < ?
                """,
                (
                    rooms_required,
                    room_type_id,
                    check_in,
                    check_out
                )
            )

            # 6. Return booking result
            return {
                "status": "confirmed",
                "booking_id": booking_id,
                "hotel": booking_details["hotel"],
                "room_type": booking_details["room_type"],
                "check_in": check_in,
                "check_out": check_out,
                "rooms_booked": rooms_required,
                "total_price": total_price,
                "message": "Booking confirmed successfully."
            }

    except Exception as e:
        return {
            "status": "failed",
            "message": f"Booking failed: {str(e)}"
        }
