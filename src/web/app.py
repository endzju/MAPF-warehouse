from pathlib import Path

import dash
from dash import Input, Output, callback, dcc, html, page_container

ROOT = Path(__file__).resolve().parent

app = dash.Dash(
    __name__,
    use_pages=True,
    pages_folder=str(ROOT / "pages"),
    assets_folder=str(ROOT / "assets"),
    suppress_callback_exceptions=True,
    title="MAPF Warehouse",
    update_title=None,
)
server = app.server


def _nav_links(pathname: str):
    links = []
    pages = sorted(dash.page_registry.values(), key=lambda page: page["order"])
    for page in pages:
        class_name = "active" if page["path"] == pathname else ""
        links.append(
            dcc.Link(page["name"], href=page["path"], className=class_name)
        )
    return links


app.layout = html.Div(
    children=[
        dcc.Location(id="url"),
        html.Header(
            className="navbar",
            children=[
                html.Span("MAPF Warehouse", className="brand"),
                html.Nav(id="nav-links", className="nav-links"),
            ],
        ),
        html.Main(page_container, className="page"),
    ]
)


@callback(Output("nav-links", "children"), Input("url", "pathname"))
def render_nav(pathname: str):
    return _nav_links(pathname or "/")


def main() -> None:
    app.run(debug=False, port=8050)


if __name__ == "__main__":
    main()
