-- Enable foreign key constraints
PRAGMA foreign_keys = ON;

-- =========================================
-- TABLE 1: HOTELS
-- =========================================

CREATE TABLE IF NOT EXISTS hotels (
    hotel_id TEXT PRIMARY KEY,
    hotel_name TEXT NOT NULL,
    location TEXT NOT NULL,
    address TEXT,
    star_rating INTEGER
        CHECK (star_rating BETWEEN 1 AND 5)
);

-- =========================================
-- TABLE 2: ROOM TYPES
-- =========================================

CREATE TABLE IF NOT EXISTS room_types (
    room_type_id INTEGER PRIMARY KEY AUTOINCREMENT,
    hotel_id TEXT NOT NULL,
    room_name TEXT NOT NULL,
    capacity INTEGER NOT NULL CHECK (capacity > 0),
    description TEXT,

    FOREIGN KEY (hotel_id)
        REFERENCES hotels(hotel_id),

    UNIQUE (hotel_id, room_name)
);

-- =========================================
-- TABLE 3: ROOM INVENTORY
-- =========================================

CREATE TABLE IF NOT EXISTS room_inventory (
    inventory_id INTEGER PRIMARY KEY AUTOINCREMENT,
    room_type_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    total_rooms INTEGER NOT NULL CHECK (total_rooms >= 0),
    available_rooms INTEGER NOT NULL
        CHECK (
            available_rooms >= 0
            AND available_rooms <= total_rooms
        ),
    price_per_night REAL NOT NULL CHECK (price_per_night >= 0),

    FOREIGN KEY (room_type_id)
        REFERENCES room_types(room_type_id),

    UNIQUE (room_type_id, date)
);

-- =========================================
-- TABLE 4: BOOKINGS
-- =========================================
CREATE TABLE IF NOT EXISTS bookings (
    booking_id INTEGER PRIMARY KEY AUTOINCREMENT,
    room_type_id INTEGER NOT NULL,
    check_in TEXT NOT NULL,
    check_out TEXT NOT NULL,
    rooms_booked INTEGER NOT NULL CHECK (rooms_booked > 0),
    booking_status TEXT NOT NULL DEFAULT 'Confirmed',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (room_type_id)
        REFERENCES room_types(room_type_id),
    
    CHECK (check_out > check_in)
);
