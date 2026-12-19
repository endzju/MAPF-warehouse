import dash
from dash import html

dash.register_page(__name__, path="/orders", name="Orders", order=3)

layout = html.Div()
