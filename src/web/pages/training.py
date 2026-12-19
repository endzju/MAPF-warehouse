import dash
from dash import html

dash.register_page(__name__, path="/training", name="Training", order=4)

layout = html.Div()
