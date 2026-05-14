function checkReview() {
    const review = document.getElementById("review").value;

    if (review.trim() === "") {
        alert("Please enter a review");
        return;
    }

    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ review: review })
    })
    .then(response => response.json())
    .then(data => {
        document.getElementById("result").innerText = data.prediction;
    })
    .catch(error => {
        console.error("Error:", error);
        alert("Error connecting to backend!");
    });
}