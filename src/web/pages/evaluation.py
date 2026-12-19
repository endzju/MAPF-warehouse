import dash
from dash import html

dash.register_page(__name__, path="/evaluation", name="Evaluation", order=5)

layout = html.Div()
