# Firestore Security Specification

## 1. Data Invariants
1. Every document under `/users/{userId}`, `/users/{userId}/private/info`, and `/progress/{userId}` belongs strictly to the authenticated Firebase user whose `uid == userId`, with `request.auth.token.email_verified == true`.
2. Non-admin users may only register with `role == "s"` (student) and cannot escalate their own `role` to `"t"` (teacher) on create or update.
3. Teacher/Admin privileges are derived exclusively from verified admin email (`omykajzere25@gmail.com`) or existence of `/admins/{request.auth.uid}`.
4. PII (`email`) is isolated in `/users/{userId}/private/info` and readable only by the owner or an admin.
5. All `createdAt` and `updatedAt` timestamps must match `request.time`; `uid` and `createdAt` are immutable after creation.
6. Only admins may list `/users` or read other users' profiles/progress.

## 2. Dirty Dozen Payloads (Must Return PERMISSION_DENIED)
1. Unauthenticated read or write on `/users/{uid}` -> DENIED.
2. Self-assigning `role: "t"` on `/users/{uid}` by non-admin user -> DENIED.
3. Updating `role` from `"s"` to `"t"` on `/users/{uid}` by owner -> DENIED.
4. Reading `/users/{otherUid}` or `/users/{otherUid}/private/info` by non-admin -> DENIED.
5. Listing `/users` collection by non-admin student -> DENIED.
6. Shadow field injection (`{ ..., isVerified: true }`) on `/users/{uid}` or `/progress/{uid}` -> DENIED.
7. Spoofed `uid` (`data.uid != userId`) in `/users/{uid}` or `/progress/{uid}` -> DENIED.
8. Client-forged timestamp (`createdAt != request.time` or `updatedAt != request.time`) -> DENIED.
9. Unverified email (`request.auth.token.email_verified == false`) write attempt -> DENIED.
10. Oversized ID path poisoning (`userId.size() > 128` or invalid chars) -> DENIED.
11. Modifying immutable `createdAt` or `uid` on update -> DENIED.
12. Creating `/admins/{uid}` by a non-admin user -> DENIED.
