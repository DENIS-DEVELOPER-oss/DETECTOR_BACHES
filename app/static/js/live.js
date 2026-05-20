(() => {
  const img = document.getElementById("stream");
  const startBtn = document.getElementById("start");
  const stopBtn = document.getElementById("stop");
  const confInput = document.getElementById("confidence");
  const deviceInput = document.getElementById("device");

  startBtn.addEventListener("click", () => {
    // Pasamos el índice de cámara y el umbral como query params al stream.
    // El servidor leerá device=N y abrirá cv2.VideoCapture(N).
    const params = new URLSearchParams({
      device: deviceInput.value,
      confidence: confInput.value,
      t: Date.now(),  // rompe la caché del navegador
    });
    img.src = `/camara/vivo/stream?${params}`;
    startBtn.disabled = true;
    stopBtn.disabled = false;
  });

  stopBtn.addEventListener("click", () => {
    img.src = "";
    startBtn.disabled = false;
    stopBtn.disabled = true;
  });
})();
