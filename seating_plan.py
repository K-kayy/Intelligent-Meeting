import pandas as pd
import streamlit as st


STATUS_STYLE = {
    "Verified": ("#99EFE5", "#004D47", "Verified"),
    "Absent": ("#FFDAD6", "#93000A", "Absent"),
    "Empty": ("#E1E1EF", "#00236F", "Empty"),
}


def _myanmar_digits(value: int) -> str:
    return str(value).translate(str.maketrans("0123456789", "၀၁၂၃၄၅၆၇၈၉"))


def _seat_label(number: int) -> str:
    row_letter = chr(ord("A") + (number - 1) // 5)
    seat_number = ((number - 1) % 5) + 1
    return f"{row_letter}{seat_number}"


def render_attendance_summary(summary: dict | None) -> None:
    if summary is None:
        return

    present_count = int(
        summary.get("seated_present_count", summary.get("present_count", 0))
    )
    absent_count = int(
        summary.get("seated_absent_count", summary.get("absent_count", 0))
    )
    total_members = int(
        summary.get("seated_total_count", present_count + absent_count)
    )
    empty_count = int(summary.get("empty_count", max(35 - total_members, 0)))

    attendance_table = pd.DataFrame(
        [
            {
                "စာရင်း": "တက်ရောက်မှု",
                "တက်ရောက်": _myanmar_digits(present_count),
                "ပျက်ကွက်": _myanmar_digits(absent_count),
                "ခုံအလွတ်": _myanmar_digits(empty_count),
                "စုစုပေါင်း": _myanmar_digits(total_members),
            },
            {
                "စာရင်း": "မဲပေးနိုင်သူ",
                "တက်ရောက်": _myanmar_digits(present_count),
                "ပျက်ကွက်": _myanmar_digits(absent_count),
                "ခုံအလွတ်": _myanmar_digits(empty_count),
                "စုစုပေါင်း": _myanmar_digits(total_members),
            },
        ]
    )
    styled_attendance_table = (
        attendance_table.style
        .set_properties(
            subset=["တက်ရောက်", "ပျက်ကွက်", "ခုံအလွတ်", "စုစုပေါင်း"],
            **{
                "text-align": "center",
                "font-size": "1.2rem",
                "font-weight": "800",
            },
        )
        .set_table_styles(
            [
            {
                "selector": "table",
                "props": [
                    ("border-collapse", "separate"),
                    ("border-spacing", "0"),
                    ("border", "1px solid #00236F"),
                    ("border-radius", "8px"),
                    ("overflow", "hidden"),
                ],
            },
            {
                "selector": "thead th",
                "props": [
                    ("background-color", "#00236F"),
                    ("color", "#FFFFFF"),
                    ("font-size", "1.35rem"),
                    ("font-weight", "800"),
                    ("text-align", "center"),
                    ("padding", "0.65rem 0.75rem"),
                    ("border-bottom", "1px solid #00236F"),
                ],
            },
            {
                "selector": "tbody td",
                "props": [
                    ("color", "#111827"),
                    ("font-size", "1.2rem"),
                    ("font-weight", "800"),
                    ("text-align", "center"),
                    ("padding", "0.65rem 0.75rem"),
                    ("border-bottom", "1px solid #D5DEEF"),
                ],
            },
            {
                "selector": "tbody td:first-child",
                "props": [
                    ("text-align", "center"),
                    ("font-weight", "800"),
                    ("font-size", "1.2rem"),
                ],
            },
            {
                "selector": "tbody tr:nth-child(even) td",
                "props": [("background-color", "#E8EEF9")],
            },
            {
                "selector": "tbody tr:nth-child(odd) td",
                "props": [("background-color", "#F7F9FC")],
            },
            ]
        )
    )
    st.html(
        """
        <style>
          [data-testid="stTable"] thead th,
          [data-testid="stTable"] thead th p,
          [data-testid="stTable"] thead th span,
          [data-testid="stTable"] thead th div {
            color: #FFFFFF !important;
            text-align: center !important;
          }
        </style>
        """
    )
    st.table(
        styled_attendance_table,
        hide_index=True,
        alt="တက်ရောက်မှုနှင့် မဲပေးနိုင်သူ အရေအတွက်စာရင်း",
    )


def build_seats(seat_df: pd.DataFrame | None = None) -> dict[str, dict]:
    seats = {
        _seat_label(number): {
            "status": "Empty",
            "name": "",
            "member_id": "",
            "role": "",
            "constituency": "",
        }
        for number in range(1, 36)
    }

    if seat_df is None or seat_df.empty:
        return seats

    for _, row in seat_df.iterrows():
        seat_text = str(row.get("Seat", "")).strip().upper()
        seat_parts = seat_text.replace("-", " ").split()
        if (
            len(seat_parts) >= 2
            and seat_parts[0] in "ABCDEFG"
            and seat_parts[1].isdigit()
            and 1 <= int(seat_parts[1]) <= 5
        ):
            seat_id = f"{seat_parts[0]}{int(seat_parts[1])}"
        else:
            member_id = str(row.get("Member_ID", "")).strip()
            try:
                number = int(member_id)
            except (TypeError, ValueError):
                continue
            if not 1 <= number <= 35:
                continue
            seat_id = _seat_label(number)

        attendance = str(row.get("Attendance", "")).strip().upper()
        status = "Verified" if attendance == "PRESENT" else "Absent"
        seats[seat_id] = {
            "status": status,
            "name": str(row.get("Name", "")).strip(),
            "member_id": str(row.get("Member_ID", "")).strip(),
            "role": str(row.get("Role", "")).strip(),
            "constituency": str(row.get("Constituency", "")).strip(),
        }
    return seats


def render_seating_plan(
    seat_df: pd.DataFrame,
    summary: dict | None = None,
    show_seat_details: bool = True,
) -> None:
    seats = build_seats(seat_df)
    if st.session_state.get("seating_plan_selected") not in seats:
        st.session_state.seating_plan_selected = "A1"

    verified_count = sum(seat["status"] == "Verified" for seat in seats.values())
    absent_count = sum(seat["status"] == "Absent" for seat in seats.values())
    empty_count = sum(seat["status"] == "Empty" for seat in seats.values())

    if show_seat_details:
        header_col, search_col = st.columns([3, 2], vertical_alignment="center")
        with header_col:
            st.markdown(
                """
                <div style="
                    width: 100%;
                    min-height: 42px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    text-align: center;
                    color: #30343B;
                    font-size: 1.35rem;
                    transform: translateY(-6px);
                ">
                    Select a seat to view member and attendance details.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with search_col:
            with st.form("seat_search_form"):
                input_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
                with input_col:
                    seat_search = st.text_input(
                        "Seat number",
                        placeholder="Find A1-G5 or 1-35",
                        label_visibility="collapsed",
                    )
                with button_col:
                    search_submitted = st.form_submit_button("Search", width="stretch")

        if search_submitted:
            cleaned_seat = seat_search.strip().upper().replace(" ", "")
            if cleaned_seat and len(cleaned_seat) >= 2:
                row_letter = cleaned_seat[0]
                seat_digits = cleaned_seat[1:]
                if (
                    row_letter in "ABCDEFG"
                    and seat_digits.isdigit()
                    and 1 <= int(seat_digits) <= 5
                ):
                    seat_id = f"{row_letter}{int(seat_digits)}"
                else:
                    seat_id = ""
            else:
                digits = "".join(character for character in cleaned_seat if character.isdigit())
                seat_id = (
                    _seat_label(int(digits))
                    if digits and 1 <= int(digits) <= 35
                    else ""
                )
            if seat_id:
                if seat_id in seats:
                    st.session_state.seating_plan_selected = seat_id
                else:
                    st.warning("Enter a seat from A1 to G5, or a number from 1 to 35.")
            else:
                st.warning("Enter a seat from A1 to G5, or a number from 1 to 35.")

    selected_id = st.session_state.seating_plan_selected
    seat_styles = []
    for seat_id, seat in seats.items():
        background, foreground, _ = STATUS_STYLE[seat["status"]]
        border = "#00236F" if seat_id == selected_id else background
        thickness = "2px" if seat_id == selected_id else "1px"
        seat_styles.append(
            f"""
            .st-key-seat_{seat_id} button {{
                background-color: {background} !important;
                border: {thickness} solid {border} !important;
                color: {foreground} !important;
            }}
            """
        )
    st.html(f"<style>{''.join(seat_styles)}</style>")

    selected = seats[selected_id]
    if show_seat_details:
        st.html(
            """
            <style>
              .st-key-seat_detail {
                background: #00236F !important;
                border: 1px solid #001B57 !important;
                border-radius: 12px;
                padding: 16px;
              }
              .st-key-seat_detail h3,
              .st-key-seat_detail p,
              .st-key-seat_detail span,
              .st-key-seat_detail strong,
              .st-key-seat_detail div {
                color: #FFFFFF !important;
              }
            </style>
            """
        )
        with st.container(border=True, key="seat_detail"):
            st.markdown(f"### Seat {selected_id}")
            if selected["name"]:
                st.write(f"**{selected['name']}**")
                st.caption(
                    f"{selected['member_id']} | {selected['role']} | "
                    f"{selected['constituency']} | {selected['status']}"
                )
            else:
                st.write("No member assigned")
                st.caption("Empty seat")

    for row_start in range(1, 36, 5):
        seat_columns = st.columns(5, gap="small")
        for column, number in zip(seat_columns, range(row_start, min(row_start + 5, 36))):
            seat_id = _seat_label(number)
            seat = seats[seat_id]
            icon = (
                ":material/check_circle:"
                if seat["status"] == "Verified"
                else ":material/cancel:"
                if seat["status"] == "Absent"
                else ":material/event_seat:"
            )
            with column:
                if st.button(
                    f"{seat_id}  {seat['status']}",
                    key=f"seat_{seat_id}",
                    icon=icon,
                    type="primary" if seat_id == selected_id else "secondary",
                    width="stretch",
                ):
                    st.session_state.seating_plan_selected = seat_id
                    st.rerun()

    if show_seat_details:
        card_columns = st.columns(3, gap="small")
        card_data = [
            ("တက်ရောက်သူ", verified_count),
            ("ပျက်ကွက်သူ", absent_count),
            ("ခုံအလွတ်", empty_count),
        ]
        for column, (label, value) in zip(card_columns, card_data):
            with column:
                display_value = _myanmar_digits(value)
                st.markdown(
                    f"""
                    <div style="
                        min-height: 96px;
                        border: 1px solid rgba(49,51,63,.2);
                        border-radius: 12px;
                        background: #00236F;
                        overflow: hidden;
                        display: flex;
                        flex-direction: column;
                        justify-content: space-between;
                        align-items: center;
                        text-align: center;
                        box-shadow: 0 1px 2px rgba(0,35,111,.18);
                    ">
                        <div style="padding: 14px 8px 8px; font-size: 0.95rem; color: #ffffff;">{label}</div>
                        <div style="
                            width: 100%;
                            padding: 10px 8px 12px;
                            font-size: 1.8rem;
                            font-weight: 700;
                            color: #ffffff;
                            background: rgba(255,255,255,0.08);
                        ">{display_value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )



if __name__ == "__main__":
    st.set_page_config(page_title="Assembly hall seating plan", layout="wide")
    render_seating_plan(build_seats())
