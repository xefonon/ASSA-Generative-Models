window.MathJax = {
  tex: {
    inlineMath: [['\\(', '\\)']],
    displayMath: [['\\[', '\\]']],
    processEscapes: true,
    processRefs: true,
    processEnvironments: true
  },
  chtml: {
    font: 'mathjax-tex'  // Options include 'TeX', 'STIX-Web', 'Asana Math', etc.
  },
  startup: {
    ready: () => {
      console.log('MathJax is loaded and ready with font: mathjax-asana (Asana Math)');
      MathJax.startup.defaultReady();
    }
  }
};
