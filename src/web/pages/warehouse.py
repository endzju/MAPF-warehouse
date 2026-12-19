import dash
from dash import html

dash.register_page(__name__, path="/warehouse", name="Warehouse", order=2)

layout = html.Div()
