// Validasi form sebelum submit
document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictForm');
  if (form) {
    form.addEventListener('submit', (e) => {
      const income  = parseFloat(document.querySelector('[name=annual_income]').value);
      const score   = parseFloat(document.querySelector('[name=spending_score]').value);
      const age     = parseInt(document.querySelector('[name=age]').value);
      if (income < 15 || income > 200) {
        e.preventDefault();
        alert('Annual income harus antara 15 dan 200 (k$)');
      } else if (score < 1 || score > 100) {
        e.preventDefault();
        alert('Spending score harus antara 1 dan 100');
      } else if (age < 15 || age > 80) {
        e.preventDefault();
        alert('Usia harus antara 15 dan 80 tahun');
      }
    });
  }
});