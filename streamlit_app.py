from pathlib import Path
import uuid

import streamlit as st

from browser_camera import browser_camera_frame
from meeting_engine import MeetingEngine
from seating_plan import render_attendance_summary, render_seating_plan
from stitch_theme import apply_stitch_style, render_stitch_header
from ai_summarizer import render_ai_summarizer


st.set_page_config(
    page_title="Pyidaungsu Meeting Dashboard",
    layout="wide",
)
apply_stitch_style()

st.session_state.setdefault("dashboard_role", None)
st.session_state.setdefault("dashboard_member", None)
st.session_state.setdefault("voter_id", f"voter_{uuid.uuid4().hex[:8]}")
st.session_state.setdefault("face_login_session_id", uuid.uuid4().hex)


@st.cache_resource
def get_engine(enable_camera: bool) -> MeetingEngine:
    return MeetingEngine(enable_camera=enable_camera)


engine = get_engine(enable_camera=False)
members_info = engine.get_members_info()
member_names = [member["Name"] for member in members_info]


def logout():
    engine.clear_latest_recognition(st.session_state.face_login_session_id)
    st.session_state.dashboard_role = None
    st.session_state.dashboard_member = None


def role_for_recognized_member(name: str) -> str | None:
    matching_members = [
        member for member in members_info if member["Name"] == name
    ]
    if len(matching_members) != 1:
        return None

    try:
        is_admin = int(matching_members[0].get("is_admin", -1))
    except (TypeError, ValueError):
        return None

    if is_admin == 1:
        return "Admin"
    if is_admin == 0:
        return "Member"
    return None


def render_face_login():
    st.title("Face recognition sign in", icon=":material/face:")
    st.caption("Use your device camera. Your registered face determines your role.")
    login_session_id = st.session_state.face_login_session_id

    @st.fragment
    def live_login_camera():
        boxes = engine.get_login_boxes(login_session_id)
        frame = browser_camera_frame(
            key="face_login_camera",
            boxes=boxes,
        )
        if frame is not None:
            engine.submit_login_frame(login_session_id, frame)

        recognition_status = engine.get_face_recognition_status(login_session_id)
        if recognition_status:
            if recognition_status.startswith("Loading"):
                st.info(recognition_status)
            else:
                st.warning(recognition_status)

        recognition = engine.get_latest_recognition(login_session_id)
        if recognition is None:
            st.caption(
                "Waiting for one registered face. Unknown or multiple faces "
                "will not be granted access."
            )
            return

        member_name = str(recognition["name"])
        role = role_for_recognized_member(member_name)
        if role is None:
            st.error("Access denied: this face has no valid member role.")
            return

        st.session_state.dashboard_role = role
        st.session_state.dashboard_member = member_name
        st.rerun()

    live_login_camera()
    st.caption(
        "The live preview uses only your browser camera. Unknown or multiple faces "
        "will not be granted access."
    )
    st.warning(
        "Basic anti-spoof screening is enabled, but it cannot guarantee "
        "protection from every photo or video attack. Avoid using face-only "
        "sign-in as the sole protection for sensitive admin access."
    )


def render_common_attendance(snap: dict):
    left, right = st.columns([1.2, 1])

    with left:
        if snap["discussion_log"]:
            st.markdown("### Floor discussion")
            for entry in snap["discussion_log"][-6:]:
                st.write(f"**[{entry['time']}] {entry['speaker']}:** {entry['note']}")
        render_member_controls(snap)

    with right:
        @st.fragment(run_every="2s")
        def live_member_voting():
            render_voting(
                active_engine.get_summary(),
                member_view=True,
                session_id=st.session_state.face_login_session_id,
            )

        live_member_voting()
        render_member_finish_controls()


def render_voting(
    snap: dict,
    member_view: bool = False,
    session_id: str | None = None,
):
    st.subheader("Voting")
    if snap["question"]:
        st.info(f"**အဆို:** {snap['question']}")
    else:
        st.info(
            "Waiting for an admin to upload a question.",
            icon=":material/info:",
        )

    st.write(
        "**Voting status:** "
        + ("Open" if snap["voting_open"] else "Closed")
    )
    can_vote = bool(snap["voting_open"] and snap["question"])

    if member_view:
        round_id = str(snap.get("voting_round_id", ""))
        member_name = str(st.session_state.dashboard_member or "")
        round_state_key = "member_vote_verification_round"
        verified_state_key = "member_vote_verified_round"
        if st.session_state.get(round_state_key) != round_id:
            if session_id and round_id:
                active_engine.reset_login_verification(session_id)
            st.session_state[round_state_key] = round_id
            st.session_state[verified_state_key] = None

        if can_vote and round_id and session_id:
            if active_engine.has_member_voted(member_name):
                st.info("You have already voted in this round.")
                st.session_state[verified_state_key] = None
            else:
                st.info("Verify your face to unlock voting.")
                frame = browser_camera_frame(
                    key=f"face_vote_camera_{session_id}",
                    boxes=active_engine.get_login_boxes(session_id),
                )
                if frame is not None:
                    active_engine.submit_login_frame(session_id, frame)

                recognition_status = active_engine.get_face_recognition_status(
                    session_id
                )
                if recognition_status:
                    if recognition_status.startswith("Loading"):
                        st.info(recognition_status)
                    else:
                        st.warning(recognition_status)

                recognition = active_engine.get_latest_recognition(session_id)
                is_verified = (
                    st.session_state.get(verified_state_key) == round_id
                )
                if recognition:
                    recognized_name = str(recognition["name"])
                    if recognized_name != member_name:
                        st.session_state[verified_state_key] = None
                        st.warning(
                            "The recognized face does not match the signed-in member."
                        )
                    elif active_engine.authorize_member_vote(
                        session_id,
                        member_name,
                        round_id,
                    ):
                        st.session_state[verified_state_key] = round_id
                        is_verified = True

                if is_verified:
                    st.success(f"Face verified: {member_name}")
                    vote_columns = st.columns(3)
                    vote_choices = (
                        ("ထောက်ခံ", "Yes"),
                        ("ကြားနေ", "Abstain"),
                        ("ကန့်ကွက်", "No"),
                    )
                    for column, (label, choice) in zip(vote_columns, vote_choices):
                        if column.button(
                            label,
                            width="stretch",
                            key=f"dashboard_member_vote_{choice.lower()}",
                        ):
                            ok, message = active_engine.cast_verified_vote(
                                session_id,
                                choice,
                                round_id,
                            )
                            (st.success if ok else st.warning)(message)
                            if ok:
                                st.session_state[verified_state_key] = None
                                st.rerun()
                else:
                    st.caption("Keep your face in the camera view to verify.")
    else:
        vote_columns = st.columns(3)
        if vote_columns[0].button(
            "ထောက်ခံ",
            disabled=not can_vote,
            width="stretch",
            key="dashboard_vote_yes",
        ):
            ok, message = active_engine.cast_vote(
                st.session_state.voter_id,
                "Yes",
            )
            (st.success if ok else st.warning)(message)
        if vote_columns[1].button(
            "ကြားနေ",
            disabled=not can_vote,
            width="stretch",
            key="dashboard_vote_abstain",
        ):
            ok, message = active_engine.cast_vote(
                st.session_state.voter_id,
                "Abstain",
            )
            (st.success if ok else st.warning)(message)
        if vote_columns[2].button(
            "ကန့်ကွက်",
            disabled=not can_vote,
            width="stretch",
            key="dashboard_vote_no",
        ):
            ok, message = active_engine.cast_vote(
                st.session_state.voter_id,
                "No",
            )
            (st.success if ok else st.warning)(message)

    if member_view:
        metric_labels = ("စုစုပေါင်း", "ထောက်ခံ", "ကြားနေ", "ကန့်ကွက်")
        metric_values = (
            snap["total_votes"],
            snap["yes_count"],
            snap["abstain_count"],
            snap["no_count"],
        )
        header_cells = "".join(
            f'<th style="background:#00236F;color:#FFFFFF;padding:10px 6px;text-align:center;border:1px solid #FFFFFF;">{label}</th>'
            for label in metric_labels
        )
        digits = str.maketrans("0123456789", "၀၁၂၃၄၅၆၇၈၉")
        value_cells = "".join(
            f'<td style="background:#E8EEF9;color:#00236F;padding:12px 6px;text-align:center;font-size:1.35rem;font-weight:800;border:1px solid #00236F;">{str(value).translate(digits)}</td>'
            for value in metric_values
        )
        st.markdown(
            f"""
            <table style="width:100%;border-collapse:collapse;background:#FFFFFF;border:2px solid #00236F;">
              <thead><tr>{header_cells}</tr></thead>
              <tbody><tr>{value_cells}</tr></tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
    else:
        metric_columns = st.columns(4)
        metric_columns[0].metric("Total votes", snap["total_votes"])
        metric_columns[1].metric("ထောက်ခံ", snap["yes_count"])
        metric_columns[2].metric("ကြားနေ", snap["abstain_count"])
        metric_columns[3].metric("ကန့်ကွက်", snap["no_count"])


def render_member_controls(snap: dict):
    st.subheader("Member actions")
    member_name = st.session_state.dashboard_member

    st.text_input(
        "Member",
        value=member_name or "",
        disabled=True,
        key="dashboard_member_readonly",
    )
    selected_member = member_name

    topic = st.text_input(
        "Speaking topic",
        key="dashboard_speaking_topic",
    )
    if st.button(
        "Request microphone",
        type="primary",
        width="stretch",
        key="dashboard_mic_request",
    ):
        active_engine.request_mic(selected_member, topic)
        st.rerun()


def render_admin_controls(snap: dict):
    st.subheader("မဲခွဲဆုံးဖြတ်မည့် အဆိုပြုချက်")

    question = st.text_input(
        "မဲခွဲဆုံးဖြတ်မည့် အဆိုပြုချက်",
        label_visibility="collapsed",
        key="dashboard_question",
    )
    if st.button(
        "Upload question",
        type="primary",
        width="stretch",
        key="dashboard_upload_question",
    ):
        if question.strip():
            active_engine.upload_question(question)
            st.success("Question uploaded.")
        else:
            st.warning("Enter a question first.")

    clear_mic = st.checkbox(
        "Clear microphone queue on reset",
        key="dashboard_clear_mic",
    )
    clear_discussion = st.checkbox(
        "Clear discussion log on reset",
        key="dashboard_clear_discussion",
    )
    clear_attendance = st.checkbox(
        "Clear attendance on reset",
        value=False,
        key="dashboard_clear_attendance",
    )
    if st.button(
        "Close voting",
        width="stretch",
        key="dashboard_close_voting",
    ):
        active_engine.close_voting()
        st.info("Voting closed.")

    if st.button(
        "Reset voting round",
        width="stretch",
        key="dashboard_reset_voting",
    ):
        active_engine.reset_voting_round(
            clear_mic_requests=clear_mic,
            clear_discussion=clear_discussion,
            clear_attendance=clear_attendance,
        )
        st.info("Voting round reset.")


def render_admin_speaking_requests(snap: dict):
    st.subheader("Requests to speak")
    pending_requests = [
        request
        for request in snap["mic_requests"]
        if request.get("status", "pending") == "pending"
    ]
    if not pending_requests:
        st.caption("No pending requests.")
    for request in pending_requests:
        st.write(
            f"**{request['name']}** — Seat {request['seat']} · "
            f"{request['topic']} · {request['time']}"
        )
        approve_col, decline_col = st.columns(2)
        request_id = request["request_id"]
        if approve_col.button(
            "Approve",
            key=f"approve_speak_{request_id}",
            width="stretch",
        ):
            active_engine.update_mic_request(request_id, "approved")
            st.rerun()
        if decline_col.button(
            "Decline",
            key=f"decline_speak_{request_id}",
            width="stretch",
        ):
            active_engine.update_mic_request(request_id, "declined")
            st.rerun()

    if snap["discussion_log"]:
        st.markdown("### Floor discussion")
        for entry in snap["discussion_log"][-6:]:
            st.write(f"**[{entry['time']}] {entry['speaker']}:** {entry['note']}")


def render_admin_finish_controls():
    st.divider()
    if st.button(
        "Finish meeting and create summary",
        type="primary",
        width="stretch",
        key="dashboard_finish_meeting",
    ):
        docx_path, csv_path = active_engine.finish_meeting()
        st.session_state.dashboard_summary = (
            str(docx_path),
            str(csv_path),
        )
        st.rerun()

    if "dashboard_summary" in st.session_state:
        docx_path = Path(st.session_state.dashboard_summary[0])
        csv_path = Path(st.session_state.dashboard_summary[1])
        download_columns = st.columns(2)
        if docx_path.exists():
            download_columns[0].download_button(
                "Download DOCX",
                data=docx_path.read_bytes(),
                file_name=docx_path.name,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
                key="dashboard_download_docx",
            )
        if csv_path and csv_path.exists():
            download_columns[1].download_button(
                "Download CSV",
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                width="stretch",
                key="dashboard_download_csv",
            )

    if st.button(
        "Export attendance log",
        width="stretch",
        key="dashboard_export_attendance",
    ):
        attendance_path = active_engine.export_attendance_log()
        st.session_state.dashboard_attendance = str(attendance_path)

    if "dashboard_attendance" in st.session_state:
        attendance_path = Path(st.session_state.dashboard_attendance)
        if attendance_path.exists():
            st.download_button(
                "Download attendance log",
                data=attendance_path.read_bytes(),
                file_name=attendance_path.name,
                mime="text/csv",
                width="stretch",
                key="dashboard_download_attendance",
            )


def render_member_finish_controls():
    st.divider()
    if st.button(
        "Create summary",
        type="primary",
        width="stretch",
        key="dashboard_member_create_summary",
    ):
        docx_path, csv_path = active_engine.get_latest_summary_files(
            create_if_missing=False
        )
        if docx_path or csv_path:
            st.session_state.dashboard_member_summary = (
                str(docx_path) if docx_path else "",
                str(csv_path) if csv_path else "",
            )
        else:
            st.warning("Admin has not finished the meeting yet.")

    if "dashboard_member_summary" in st.session_state:
        docx_value, csv_value = st.session_state.dashboard_member_summary
        docx_path = Path(docx_value) if docx_value else None
        csv_path = Path(csv_value) if csv_value else None
        download_columns = st.columns(2)
        if docx_path and docx_path.exists():
            download_columns[0].download_button(
                "Download DOCX",
                data=docx_path.read_bytes(),
                file_name=docx_path.name,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
                key="dashboard_member_download_docx",
            )
        if csv_path.exists():
            download_columns[1].download_button(
                "Download CSV",
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                width="stretch",
                key="dashboard_member_download_csv",
            )

    if st.button(
        "Export attendance log",
        width="stretch",
        key="dashboard_member_export_attendance",
    ):
        attendance_path = active_engine.export_attendance_log()
        st.session_state.dashboard_member_attendance = str(attendance_path)

    if "dashboard_member_attendance" in st.session_state:
        attendance_path = Path(st.session_state.dashboard_member_attendance)
        if attendance_path.exists():
            st.download_button(
                "Download attendance log",
                data=attendance_path.read_bytes(),
                file_name=attendance_path.name,
                mime="text/csv",
                width="stretch",
                key="dashboard_member_download_attendance",
            )


if st.session_state.dashboard_role is None:
    render_face_login()
    st.stop()


is_admin = st.session_state.dashboard_role == "Admin"
active_engine = engine

with st.sidebar:
    st.markdown(
        f"**Role:** {st.session_state.dashboard_role}\n\n"
        f"**Member:** {st.session_state.dashboard_member}"
    )
    if st.button("Change account", icon=":material/logout:", width="stretch"):
        logout()
        st.rerun()

snap = active_engine.get_summary()
header_label = (
    "ပြည်ထောင်စုလွှတ်တော်နာယက"
    if is_admin
    else "ပြည်ထောင်စုလွှတ်တော်ကိုယ်စားလှယ်"
)
render_stitch_header(header_label, member_header=not is_admin)

if is_admin:
    st.subheader("အစည်းအဝေးတက်ရောက်မှု ထိုင်ခုံနေရာပြဇယား")
    seat_df = active_engine.get_seating_dataframe()
    render_seating_plan(
        seat_df,
        summary=snap,
        show_seat_details=True,
    )
    render_attendance_summary(snap)

if is_admin:
    render_admin_controls(snap)
    requests_col, voting_col = st.columns([1.2, 1])
    with requests_col:
        render_admin_speaking_requests(snap)
    with voting_col:
        render_voting(snap)
    render_admin_finish_controls()
else:
    render_attendance_summary(snap)
    render_common_attendance(snap)

render_ai_summarizer()
