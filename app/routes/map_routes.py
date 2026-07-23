from __future__ import annotations

from typing import Iterable

import folium
from flask import Blueprint, current_app, jsonify, render_template, url_for

from app.config import DEFAULT_MAP_CENTER, DEFAULT_MAP_ZOOM
from app.models import PotholeRecord, Severity


bp = Blueprint("map", __name__, url_prefix="/mapa")


_SEVERITY_STYLE: dict[Severity, dict[str, str]] = {
    Severity.LEVE:     {"color": "#2563eb", "icon": "info-sign"},
    Severity.MODERADO: {"color": "#f59e0b", "icon": "warning-sign"},
    Severity.GRAVE:    {"color": "#dc2626", "icon": "exclamation-sign"},
}


@bp.get("/")
def view():
    repo = current_app.extensions["pothole_repo"]
    records: list[PotholeRecord] = repo.find_all(only_with_location=True)

    stats = {
        "total": repo.count(),
        "with_gps": len(records),
        "by_severity": repo.count_by_severity(),
    }

    map_html = _build_map_html(records)

    return render_template(
        "map.html",
        map_html=map_html,
        stats=stats,
        records=records,
    )


@bp.get("/feed")
def feed():
    feed_sub = current_app.extensions["feed"]
    return jsonify(events=feed_sub.feed, count=len(feed_sub.feed))


def _build_map_html(records: Iterable[PotholeRecord]) -> str:
    records_list = list(records)

    fmap = folium.Map(
        location=DEFAULT_MAP_CENTER,
        zoom_start=DEFAULT_MAP_ZOOM,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    layers: dict[Severity, folium.FeatureGroup] = {
        s: folium.FeatureGroup(name=f"{s.value.capitalize()}", show=True)
        for s in Severity
    }

    for record in records_list:
        if not record.has_location:
            continue
        style = _SEVERITY_STYLE[record.severity]

        thumb_url = url_for("static", filename=f"results/{record.image_filename}")
        popup_html = f"""
        <div style="min-width:200px;font-family:sans-serif;">
          <strong>Bache #{record.id}</strong><br>
          <span>Severidad: <b>{record.severity.value}</b></span><br>
          <span>Detecciones: {record.detections_count}</span><br>
          <span>Confianza: {record.max_confidence:.2f}</span><br>
          <span>Fecha: {record.captured_at:%Y-%m-%d %H:%M}</span><br>
          <img src="{thumb_url}" style="max-width:200px;margin-top:6px;border-radius:4px;">
        </div>
        """

        folium.Marker(
            location=[record.location.latitude, record.location.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"#{record.id} · {record.severity.value}",
            icon=folium.Icon(color=_severity_to_folium_color(record.severity),
                             icon=style["icon"], prefix="glyphicon"),
        ).add_to(layers[record.severity])

    for layer in layers.values():
        layer.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    if records_list:
        lats = [r.location.latitude for r in records_list]
        lons = [r.location.longitude for r in records_list]
        pad = 0.005
        sw = [min(lats) - pad, min(lons) - pad]
        ne = [max(lats) + pad, max(lons) + pad]
        fmap.fit_bounds([sw, ne])

    return fmap.get_root().render()


def _severity_to_folium_color(severity: Severity) -> str:
    mapping = {
        Severity.LEVE: "blue",
        Severity.MODERADO: "orange",
        Severity.GRAVE: "red",
    }
    return mapping[severity]
