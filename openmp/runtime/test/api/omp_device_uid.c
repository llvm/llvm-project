// RUN: %libomp-compile-and-run 2>&1 | FileCheck %s
// Linking fails for icc 18
// UNSUPPORTED: icc-18

#include <omp_testsuite.h>
#include <string.h>

int test_omp_device_uid(int device_num) {
  const char *device_uid = omp_get_uid_from_device(device_num);
  if (device_uid == NULL) {
    printf("FAIL for device %d: omp_get_uid_from_device returned NULL\n",
           device_num);
    return 0;
  }

  // libomp uses the same host UID with and without libomptarget.
  if (device_num == omp_get_initial_device() && strcmp(device_uid, "HOST")) {
    printf("FAIL for initial device: expected UID HOST, got %s\n", device_uid);
    return 0;
  }

  int device_num_from_uid = omp_get_device_from_uid(device_uid);
  if (device_num_from_uid != device_num) {
    printf(
        "FAIL for device %d: omp_get_device_from_uid returned %d (UID: %s)\n",
        device_num, device_num_from_uid, device_uid);
    return 0;
  }

  if (device_num == omp_get_initial_device())
    return 1;

  int success = 1;

// Note that the following code may be executed on the host if the host is the
// device
#pragma omp target map(tofrom : success) device(device_num)
  {
    int device_num = omp_get_device_num();

    // omp_get_uid_from_device() in the device runtime is a dummy function
    // returning NULL
    const char *device_uid = omp_get_uid_from_device(device_num);

    // omp_get_device_from_uid() in the device runtime is a dummy function
    // returning omp_invalid_device.
    int device_num_from_uid = omp_get_device_from_uid(device_uid);

    // Depending on whether we're executing on the device or the host, we either
    // got NULL as the device UID or the correct device UID.  Consequently,
    // omp_get_device_from_uid() either returned omp_invalid_device or the
    // correct device number (aka omp_get_initial_device()).
    if (device_uid ? device_num_from_uid != device_num
                   : device_num_from_uid != omp_invalid_device) {
      printf("FAIL for device %d (target): omp_get_device_from_uid returned %d "
             "(UID: %s)\n",
             device_num, device_num_from_uid, device_uid);
      success = 0;
    }
  }

  return success;
}

int main() {
  int num_devices = omp_get_num_devices();
  int num_failed = 0;
  // Check the reverse lookup independently of omp_get_uid_from_device(), so a
  // missing host UID does not prevent testing this direction as well.
  if (omp_get_device_from_uid("HOST") != omp_get_initial_device()) {
    printf("FAIL: UID HOST did not resolve to the initial device\n");
    num_failed++;
  }
  if (omp_get_uid_from_device(omp_invalid_device) != NULL) {
    printf("FAIL: omp_invalid_device did not resolve to NULL\n");
    num_failed++;
  }
  if (omp_get_device_from_uid("__libomp_nonexistent_uid__") !=
      omp_invalid_device) {
    printf("FAIL: unknown UID did not resolve to omp_invalid_device\n");
    num_failed++;
  }
  if (omp_get_device_from_uid(NULL) != omp_invalid_device) {
    printf("FAIL: NULL UID did not resolve to omp_invalid_device\n");
    num_failed++;
  }
  // The host alias is negative but must still identify the initial device.
  const char *initial_uid = omp_get_uid_from_device(omp_initial_device);
  if (initial_uid == NULL || strcmp(initial_uid, "HOST")) {
    printf("FAIL: omp_initial_device did not resolve to UID HOST\n");
    num_failed++;
  }
  // (also test initial device aka num_devices)
  for (int i = 0; i < num_devices + 1; i++) {
    if (!test_omp_device_uid(i)) {
      printf("FAIL for device %d\n", i);
      num_failed++;
    }
  }
  if (num_failed) {
    printf("FAIL\n");
    return 1;
  }
  printf("PASS\n");
  return 0;
}

// CHECK: PASS
