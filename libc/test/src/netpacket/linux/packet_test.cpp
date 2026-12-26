//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for netpacket/packet.h.
///
//===----------------------------------------------------------------------===//

#include "hdr/netpacket_packet_macros.h"
#include "hdr/offsetof_macros.h"
#include "hdr/sys_socket_macros.h"
#include "hdr/types/struct_packet_mreq.h"
#include "hdr/types/struct_sockaddr_ll.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcNetpacketPacketTest, StructSockaddrLLLayout) {
  EXPECT_EQ(sizeof(struct sockaddr_ll), static_cast<size_t>(20));
  EXPECT_EQ(alignof(struct sockaddr_ll), alignof(int));

  struct sockaddr_ll ll = {};
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_family), static_cast<size_t>(0));
  EXPECT_EQ(sizeof(ll.sll_family), static_cast<size_t>(2));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_protocol), static_cast<size_t>(2));
  EXPECT_EQ(sizeof(ll.sll_protocol), static_cast<size_t>(2));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_ifindex), static_cast<size_t>(4));
  EXPECT_EQ(sizeof(ll.sll_ifindex), static_cast<size_t>(4));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_hatype), static_cast<size_t>(8));
  EXPECT_EQ(sizeof(ll.sll_hatype), static_cast<size_t>(2));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_pkttype), static_cast<size_t>(10));
  EXPECT_EQ(sizeof(ll.sll_pkttype), static_cast<size_t>(1));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_halen), static_cast<size_t>(11));
  EXPECT_EQ(sizeof(ll.sll_halen), static_cast<size_t>(1));
  EXPECT_EQ(offsetof(struct sockaddr_ll, sll_addr), static_cast<size_t>(12));
  EXPECT_EQ(sizeof(ll.sll_addr), static_cast<size_t>(8));
}

TEST(LlvmLibcNetpacketPacketTest, StructPacketMreqLayout) {
  EXPECT_EQ(sizeof(struct packet_mreq), static_cast<size_t>(16));
  EXPECT_EQ(alignof(struct packet_mreq), alignof(int));

  struct packet_mreq mreq = {};
  EXPECT_EQ(offsetof(struct packet_mreq, mr_ifindex), static_cast<size_t>(0));
  EXPECT_EQ(sizeof(mreq.mr_ifindex), static_cast<size_t>(4));
  EXPECT_EQ(offsetof(struct packet_mreq, mr_type), static_cast<size_t>(4));
  EXPECT_EQ(sizeof(mreq.mr_type), static_cast<size_t>(2));
  EXPECT_EQ(offsetof(struct packet_mreq, mr_alen), static_cast<size_t>(6));
  EXPECT_EQ(sizeof(mreq.mr_alen), static_cast<size_t>(2));
  EXPECT_EQ(offsetof(struct packet_mreq, mr_address), static_cast<size_t>(8));
  EXPECT_EQ(sizeof(mreq.mr_address), static_cast<size_t>(8));
}

TEST(LlvmLibcNetpacketPacketTest, Macros) {
  EXPECT_EQ(SOL_PACKET, 263);

  // Packet types.
  EXPECT_EQ(PACKET_HOST, 0);
  EXPECT_EQ(PACKET_BROADCAST, 1);
  EXPECT_EQ(PACKET_MULTICAST, 2);
  EXPECT_EQ(PACKET_OTHERHOST, 3);
  EXPECT_EQ(PACKET_OUTGOING, 4);
  EXPECT_EQ(PACKET_LOOPBACK, 5);
  EXPECT_EQ(PACKET_FASTROUTE, 6);

  // Packet socket options.
  EXPECT_EQ(PACKET_ADD_MEMBERSHIP, 1);
  EXPECT_EQ(PACKET_DROP_MEMBERSHIP, 2);
  EXPECT_EQ(PACKET_RECV_OUTPUT, 3);
  EXPECT_EQ(PACKET_RX_RING, 5);
  EXPECT_EQ(PACKET_STATISTICS, 6);
  EXPECT_EQ(PACKET_COPY_THRESH, 7);
  EXPECT_EQ(PACKET_AUXDATA, 8);
  EXPECT_EQ(PACKET_ORIGDEV, 9);
  EXPECT_EQ(PACKET_VERSION, 10);
  EXPECT_EQ(PACKET_HDRLEN, 11);
  EXPECT_EQ(PACKET_RESERVE, 12);
  EXPECT_EQ(PACKET_TX_RING, 13);
  EXPECT_EQ(PACKET_LOSS, 14);
  EXPECT_EQ(PACKET_VNET_HDR, 15);
  EXPECT_EQ(PACKET_TX_TIMESTAMP, 16);
  EXPECT_EQ(PACKET_TIMESTAMP, 17);
  EXPECT_EQ(PACKET_FANOUT, 18);
  EXPECT_EQ(PACKET_TX_HAS_OFF, 19);
  EXPECT_EQ(PACKET_QDISC_BYPASS, 20);
  EXPECT_EQ(PACKET_ROLLOVER_STATS, 21);
  EXPECT_EQ(PACKET_FANOUT_DATA, 22);

  // Membership request types.
  EXPECT_EQ(PACKET_MR_MULTICAST, 0);
  EXPECT_EQ(PACKET_MR_PROMISC, 1);
  EXPECT_EQ(PACKET_MR_ALLMULTI, 2);
  EXPECT_EQ(PACKET_MR_UNICAST, 3);
}
