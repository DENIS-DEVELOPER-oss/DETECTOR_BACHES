(() => {
  const preview = document.getElementById("preview");
  const canvas = document.getElementById("canvas");
  const startBtn = document.getElementById("start");
  const captureBtn = document.getElementById("capture");
  const status = document.getElementById("status");
  const confInput = document.getElementById("confidence");

  const resultBox = document.getElementById("result");
  const rCount = document.getElementById("r-count");
  const rMax = document.getElementById("r-max");
  const rAvg = document.getElementById("r-avg");
  const rImage = document.getElementById("r-image");

  let stream = null;

  startBtn.addEventListener("click", async () => {
    const media = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    stream = media;
    preview.srcObject = media;
    captureBtn.disabled = false;
    startBtn.disabled = true;
    status.textContent = "Cámara activa.";
  });

  captureBtn.addEventListener("click", async () => {
    const w = preview.videoWidth;
    const h = preview.videoHeight;
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(preview, 0, 0, w, h);

    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92)
    );

    const form = new FormData();
    form.append("foto", blob, "captura.jpg");
    form.append("confidence", confInput.value);

    status.textContent = "Analizando...";
    captureBtn.disabled = true;

    const res = await fetch("/camara/foto", { method: "POST", body: form });
    const data = await res.json();

    rCount.textContent = data.count;
    rMax.textContent = data.max_confidence.toFixed(2);
    rAvg.textContent = data.average_confidence.toFixed(2);
    rImage.src = data.image_url + "?t=" + Date.now();
    resultBox.hidden = false;

    status.textContent = "Listo.";
    captureBtn.disabled = false;
  });

  window.addEventListener("beforeunload", () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
  });
})();
