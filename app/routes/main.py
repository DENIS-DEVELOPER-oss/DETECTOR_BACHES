from flask import Blueprint, render_template

# Blueprint para la página de inicio. Es la más simple: solo muestra el index.
bp = Blueprint("main", __name__)


@bp.get("/")
def index():
    return render_template("index.html")
