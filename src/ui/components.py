
import streamlit as st


def load_custom_css():
    from pathlib import Path

    css_path = Path(__file__).parent / "styles" / "theme.css"

    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )


def page_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def section_title(title, subtitle=None):
    st.subheader(title)

    if subtitle:
        st.caption(subtitle)


def metric_card(label, value, description=None):
    st.metric(
        label=label,
        value=value,
        help=description
    )


def status_badge(label, status=True):
    color = "#65d6c0" if status else "#e36d75"

    st.markdown(
        f"""
        <div style="
            display:inline-block;
            color:{color};
            border:1px solid {color};
            padding:5px 11px;
            border-radius:20px;
            font-size:11px;
            font-weight:700;
            letter-spacing:1px;
        ">
            {label}
        </div>
        """,
        unsafe_allow_html=True
    )
