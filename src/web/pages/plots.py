import dash
from dash import html

dash.register_page(__name__, path="/plots", name="Plots", order=6)

layout = html.Div()
