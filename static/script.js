async function uploadImage() {
    let file = document.getElementById("file").files[0];

    let formData = new FormData();
    formData.append("file", file);

    let res = await fetch("/predict", {
        method: "POST",
        body: formData
    });

    let data = await res.json();

    document.getElementById("result").innerHTML =
        `🧠 Probability: ${data.prob}% <br> Stage: ${data.stage}`;

    speakResult(data.prob, data.stage);
}