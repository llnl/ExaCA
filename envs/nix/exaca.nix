{
  src, version,

  lib, stdenv,

  cmake,

  kokkos, openmpi, nlohmann_json, gtest,
  enableOpenMP ? false
}:

stdenv.mkDerivation {
  pname = "exaca";
  inherit version src;

  nativeBuildInputs = [
    cmake
  ];

  buildInputs = [
    kokkos
    nlohmann_json
    gtest
  ];

  propagatedBuildInputs = [
    openmpi
  ];

  cmakeFlags = [
    (lib.cmakeBool "BUILD_SHARED_LIBS" true)
    (lib.cmakeBool "ExaCA_REQUIRE_EXTERNAL_JSON" true)
    (lib.cmakeBool "ExaCA_ENABLE_TESTING" false)
  ];

  doCheck = true;

  checkPhase = ''
    ${lib.optionalString enableOpenMP ''
      export OMP_NUM_THREADS=2
    ''}
    mkdir -p test
    cd test
    cp $src/examples/Inp_SmallDirSolidification.json ./
    substituteInPlace Inp_SmallDirSolidification.json --replace-fail "Inconel625.json" "$src/examples/Materials/Inconel625.json"
    substituteInPlace Inp_SmallDirSolidification.json --replace-fail "CrystalOrientationVectors.csv" "$src/examples/Substrate/CrystalOrientationVectors.csv"
    ../bin/ExaCA Inp_SmallDirSolidification.json > smoke.log 2>&1 || {
      cat smoke.log
      exit 1
    }
    cat smoke.log
    test -e TestProblemSmallDirS.json
    test -e TestProblemSmallDirS_Misorientations.vtk
    test -e TestProblemSmallDirS.vtk
    ${lib.optionalString enableOpenMP ''
      grep -F "KOKKOS_ENABLE_OPENMP: yes" smoke.log
    ''}
    cd ..
    \rm -rf test
  '';

}
